"""Export official weights and compare CPU Warp streaming against PyTorch on disjoint test windows."""

import argparse
import json

import numpy as np
import torch
import warp as wp
from newton_neural.models import FlashNeRD

from flash_train import DT, OUT, SPLIT, dataset
from flash_warp import Streaming


@torch.inference_mode()
def main(servo, adaptive4):
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    torch.set_num_threads(1)
    servo = servo or adaptive4
    name = "servo4" if adaptive4 else "servo" if servo else "free"
    dt = 0.00125 if adaptive4 else DT
    net = FlashNeRD.load(OUT / f"{name}.pt", device="cpu").eval()
    path = OUT / f"{name}.npz"
    if servo:
        from flash_servo import error_features
        from flash_staged import Servo
    else:
        weights = {
            k: v.numpy()
            for k, v in net.state_dict().items()
            if k.startswith("network.") or k.endswith((".mean", ".std"))
        }
        np.savez(path, **weights)
    frames, _, _ = dataset(3, adaptive4)
    values = []
    split = round(SPLIT * DT / dt)
    for i in (split, split + round(2.5 / dt), split + round(4 / dt), split + round(5.4 / dt)):
        history = net.history(1)
        warp = Servo(adaptive4) if servo else Streaming(path)
        for j in range(i, i + 256):
            row = {k: v[j : j + 1] for k, v in frames.items()}
            expected = net.predict(error_features(row) if servo else row, history)
            inputs = [wp.array(v.numpy(), dtype=float) for v in row.values()]
            predicted = warp.predict(*inputs)
            values.append(predicted.numpy().copy() - expected.numpy()[0])
    error = np.array(values)
    info = {
        "samples": len(values),
        "warp_vs_torch_max_rad_s2": float(np.max(np.abs(error))),
        "warp_vs_torch_rms_rad_s2": float(np.sqrt(np.mean(error**2))),
        "warp_vs_torch_max_dv_rad_s": float(np.max(np.abs(error))) * dt,
    }
    print(info)
    assert np.isfinite(error).all() and info["warp_vs_torch_max_dv_rad_s"] < 1e-4
    (OUT / (f"{name}_warp_check.json" if servo else "warp_check.json")).write_text(
        json.dumps(info, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--servo", action="store_true")
    parser.add_argument("--adaptive4", action="store_true")
    main(**vars(parser.parse_args()))
