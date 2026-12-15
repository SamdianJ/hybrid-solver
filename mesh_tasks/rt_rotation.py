"""Effect of pure axial rotation of the Bowl016 surface, with center and axis fixed."""

import json

import numpy as np
import trimesh
import warp as wp

from meshbench import ROOT, load
from rt_depth import collider


@wp.kernel(enable_backward=False)
def query(mesh: wp.uint64, vertices: wp.array[wp.vec3], distance_mm: wp.array2d[float]):
    i, j = wp.tid()
    theta = float(i) * wp.pi / 360.0
    s, c = wp.sin(theta), wp.cos(theta)
    v = vertices[j]
    p = wp.vec3(c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])
    near = wp.mesh_query_point_no_sign(mesh, p, 0.15)
    if near.result:
        hit = wp.mesh_eval_position(mesh, near.face, near.u, near.v)
        distance_mm[i, j] = wp.length(p - hit) * 1000.0


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    bowl = load("bowl")
    mesh = collider(bowl)[0]
    d = wp.full((720, len(bowl.vertices)), -1.0, dtype=float)
    wp.launch(query, dim=d.shape, inputs=[mesh.id, mesh.points, d])
    distances = d.numpy()
    assert (distances >= 0).all() and distances[0].max() < 0.0001
    bowl.apply_scale(1000.0)
    for degree in [5.5, 35, 65, 87.5, 180, 272.5, 294.5, 295]:
        theta = np.deg2rad(degree)
        sine, cosine = np.sin(theta), np.cos(theta)
        points = bowl.vertices @ [[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]
        _, ref, _ = trimesh.proximity.closest_point(bowl, points)
        np.testing.assert_allclose(ref, distances[int(degree * 2)], atol=0.0002)
    # Rotation by -theta is the reverse vertex-to-surface query.
    paired = np.hstack([distances[:361], distances[(-np.arange(361)) % 720]])
    peak = int(paired.max(1).argmax())
    result = {
        "vertices": len(bowl.vertices),
        "angle_spacing_deg": 0.5,
        "largest_sample_deg": peak * 0.5,
        "largest_distance_mm": float(paired.max()),
        "rms_at_65_deg_mm": float(np.mean(paired[130] ** 2) ** 0.5),
        "max_at_65_deg_mm": float(paired[130].max()),
        "rms_by_angle_mm": np.sqrt(np.mean(paired**2, axis=1)).tolist(),
        "max_by_angle_mm": paired.max(1).tolist(),
    }
    print({k: v for k, v in result.items() if not isinstance(v, list)})
    (ROOT / "realtime/rotation.json").write_text(json.dumps(result, indent=2) + "\n")
