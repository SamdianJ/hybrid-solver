"""One-world Warp inference for the two-block official FlashNeRD checkpoint trained in flash_train.py."""
# Warp needs mutable scalar initializers in dynamic loops.
# ruff: noqa: UP018

import numpy as np
import warp as wp


@wp.kernel
def features(
    q: wp.array2d[float],
    v: wp.array2d[float],
    target: wp.array2d[float],
    torque: wp.array2d[float],
    mean: wp.array[float],
    std: wp.array[float],
    x: wp.array[float],
):
    i = wp.tid()
    value = q[0, i % 57]
    if i >= 171:
        value = torque[0, i - 171]
    elif i >= 114:
        value = target[0, i - 114]
    elif i >= 57:
        value = v[0, i - 57]
    x[i] = wp.clamp((value - mean[i]) / std[i], -10.0, 10.0)


@wp.kernel
def linear(
    x: wp.array[float],
    weight: wp.array2d[float],
    bias: wp.array[float],
    relu: bool,
    y: wp.array[float],
):
    j = wp.tid()
    z = float(0.0)
    for i in range(x.shape[0]):
        z += x[i] * weight[i, j]
    if bias:
        z += bias[j]
    if relu:
        z = wp.max(z, 0.0)
    y[j] = z


@wp.kernel
def rms_norm(x: wp.array[float], weight: wp.array[float], residual: wp.array[float], y: wp.array[float]):
    i = wp.tid()
    if i >= 64:
        y[i] = residual[i - 64]
        return
    total = float(0.0)
    for j in range(64):
        total += x[j] * x[j]
    y[i] = x[i] * weight[i] / wp.sqrt(total / 64.0 + 1.0e-6)


@wp.kernel
def store_kv(qkv: wp.array[float], step: wp.array[int], ring: wp.array2d[float]):
    i = wp.tid()
    ring[step[0] % ring.shape[0], i] = qkv[64 + i]


@wp.kernel
def attention(
    qkv: wp.array[float],
    step: wp.array[int],
    ring: wp.array2d[float],
    bias: wp.array2d[float],
    weights: wp.array2d[float],
):
    head = wp.tid()
    span = ring.shape[0]
    t = step[0]
    peak = float(-1.0e30)
    for slot in range(span):
        score = float(-1.0e30)
        if slot <= t:
            dot = float(0.0)
            for j in range(32):
                dot += qkv[head * 32 + j] * ring[slot, j]
            score = dot * 0.1767766953 + bias[head, (t - slot) % span]
        weights[head, slot] = score
        peak = wp.max(peak, score)
    denom = float(0.0)
    for slot in range(span):
        p = wp.exp(weights[head, slot] - peak)
        denom += p
        weights[head, slot] = p
    for slot in range(span):
        weights[head, slot] = weights[head, slot] / denom


@wp.kernel
def merge(qkv: wp.array[float], weights: wp.array2d[float], ring: wp.array2d[float], y: wp.array[float]):
    i = wp.tid()
    if i < 64:
        total = float(0.0)
        for slot in range(ring.shape[0]):
            total += weights[i // 32, slot] * ring[slot, 32 + i % 32]
        y[i] = total
    else:
        g = qkv[i + 64]
        y[i] = g * qkv[i + 192] / (1.0 + wp.exp(-g))


@wp.kernel
def readout(
    x: wp.array[float],
    hidden: wp.array[float],
    direct: wp.array2d[float],
    skip: wp.array[float],
    weight: wp.array2d[float],
    bias: wp.array[float],
    mean: wp.array[float],
    std: wp.array[float],
    step: wp.array[int],
    out: wp.array[float],
):
    j = wp.tid()
    total = float(0.0)
    for i in range(96):
        total += hidden[i] * weight[i, j]
    value = float(0.0)
    for i in range(228):
        value += x[i] * direct[i, j]
    out[j] = mean[j] + std[j] * (total + bias[j] + value + skip[j])
    if j == 0:
        step[0] += 1


class Streaming:
    def __init__(self, path):
        self.w = {}
        with np.load(path) as state:
            for k in state.files:
                values = state[k]
                if k.endswith(".weight") and values.ndim == 2:
                    values = values.T.copy()
                self.w[k] = wp.array(values, dtype=float)
        self.rings = [wp.zeros((size, 64), dtype=float) for size in (3, 2)]
        self.step = wp.zeros(1, dtype=int)
        self.p = wp.empty((2, 3), dtype=float)
        self.x, self.h, self.norm, self.qkv, self.mix, self.head, self.top, self.out = [
            wp.empty(width, dtype=float) for width in (228, 64, 64, 384, 192, 292, 96, 57)
        ]

    def predict(self, q, v, target, force):
        w = self.w
        wp.launch(
            features,
            228,
            inputs=[q, v, target, force, w["feature_normalizer.mean"], w["feature_normalizer.std"], self.x],
        )
        wp.launch(
            linear, 64, inputs=[self.x, w["network.embed.weight"], w["network.embed.bias"], False, self.h]
        )
        for i, ring in enumerate(self.rings):
            prefix = f"network.backbone.blocks.{i}."
            wp.launch(rms_norm, 64, inputs=[self.h, w[prefix + "norm.weight"], None, self.norm])
            wp.launch(linear, 384, inputs=[self.norm, w[prefix + "inp.weight"], None, False, self.qkv])
            wp.launch(store_kv, 64, inputs=[self.qkv, self.step, ring])
            wp.launch(
                attention, 2, inputs=[self.qkv, self.step, ring, w[prefix + "attention.lag_bias"], self.p]
            )
            wp.launch(merge, 192, inputs=[self.qkv, self.p, ring, self.mix])
            wp.launch(linear, 64, inputs=[self.mix, w[prefix + "out.weight"], self.h, False, self.h])
        wp.launch(rms_norm, 292, inputs=[self.h, w["network.norm.weight"], self.x, self.head])
        wp.launch(
            linear,
            96,
            inputs=[
                self.head,
                w["network.readout_hidden.weight"],
                w["network.readout_hidden.bias"],
                True,
                self.top,
            ],
        )
        wp.launch(
            readout,
            57,
            inputs=[
                self.x,
                self.top,
                w["network.direct.weight"],
                w["network.direct.bias"],
                w["network.readout_out.weight"],
                w["network.readout_out.bias"],
                w["output_normalizer.mean"],
                w["output_normalizer.std"],
                self.step,
                self.out,
            ],
        )
        return self.out
