"""Piecewise-exact trajectory integration over released 2.5D Social NavMesh.

Each sample owns a closed XY square of its published spacing and a support
plane from its normal, at actor_xyz_cm. A fixed 35 cm vertical support band
allows stair samples without flattening floors. Intersections are clipped in
segment parameter space, so narrow cells and stationary intervals are retained.
This measures the released sampled surface representation, not UE geometry.
"""
from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .metric_contract import MetricDataError, POSE_REFERENCE, reject_legacy_metrics

SUPPORT_HEIGHT_CM = 35.0
INDOOR_FIXED_STATUS = "indoor_all_compliant"
PENDING_RUNTIME_TRAJECTORY = "pending_runtime_trajectory"

def static_episode_metric_values(scene_category):
    """Authored episodes carry no measured scores, including indoor episodes."""
    return "", "", PENDING_RUNTIME_TRAJECTORY

class SocialNavMesh:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        manifest = json.loads((self.folder / "manifest.json").read_text())
        measured_schema = (manifest.get("semantic_mocc_checked") is True
                           and "ground_xyz_cm is measured capsule bottom" in manifest.get("pose_height_definition", ""))
        if manifest.get("coordinate_units") != "UE world centimeters" and not measured_schema:
            raise MetricDataError("Social NavMesh must declare UE world centimeters")
        if not manifest.get("social_constraints_embedded") and not measured_schema:
            raise MetricDataError("Social NavMesh has no embedded social semantics")
        self.manifest = manifest
        model = manifest.get("evaluation_surface", {})
        with np.load(self.folder / "surface.npz", allow_pickle=False) as data:
            required = {"actor_xyz_cm"}
            if not required.issubset(data.files):
                raise MetricDataError("Incomplete Social NavMesh surface schema")
            self.xyz = np.asarray(data["actor_xyz_cm"], dtype=float)
            if "normal" in data:
                self.normal = np.asarray(data["normal"], dtype=float)
            elif model.get("surface_model") == "horizontal_at_actor_xyz":
                self.normal = np.tile([0., 0., 1.], (len(self.xyz), 1))
            else:
                raise MetricDataError("Missing explicit support-plane model")
            if "sample_spacing_cm" in data:
                spacing = np.broadcast_to(data["sample_spacing_cm"], (len(self.xyz),)).astype(float)
            elif "default_sample_spacing_cm" in model:
                spacing = np.full(len(self.xyz), float(model["default_sample_spacing_cm"]))
                if "spacing_patch" in model:
                    patch = model["spacing_patch"]
                    spacing[data["source_node_ids"] >= patch["first_source_node_id"]] = patch["sample_spacing_cm"]
            else:
                raise MetricDataError("Missing explicit sample spacing")
            self.half = spacing / 2
            mask_field = model.get("semantic_mask_field", "mocc_compliant")
            mask = data[mask_field]
            unknown = data["semantic_class"] == 0 if "semantic_class" in data else np.zeros(len(self.xyz), bool)
            self.label = np.where(unknown, 0, np.where(mask, 1, 2)).astype(np.uint8)
        n = len(self.xyz)
        if (not n or self.xyz.shape != (n, 3) or self.normal.shape != (n, 3)
                or self.half.shape != (n,) or self.label.shape != (n,)
                or not np.isfinite(self.xyz).all() or not np.isfinite(self.normal).all()
                or not np.isfinite(self.half).all() or np.any(self.half <= 0)
                or np.any(np.abs(self.normal[:, 2]) < 1e-6)):
            raise MetricDataError("Invalid Social NavMesh support cells")
        self.slopes = -self.normal[:, :2] / self.normal[:, 2, None]
        extent_z = SUPPORT_HEIGHT_CM + self.half * np.abs(self.slopes).sum(axis=1)
        self.radius = float(np.sqrt(2*self.half**2 + extent_z**2).max())
        self.tree = cKDTree(self.xyz)

    def fractions(self, start, end):
        a, b = np.asarray(start[:3], dtype=float), np.asarray(end[:3], dtype=float)
        d = b-a
        ids = np.asarray(self.tree.query_ball_point((a+b)/2, np.linalg.norm(d)/2+self.radius), dtype=int)
        if not len(ids):
            return 0.0, 1.0
        # Three linear slabs: two XY bounds and support-plane vertical offset.
        relative = a-self.xyz[ids]
        origins = np.column_stack((relative[:, :2], relative[:, 2]-(relative[:, :2]*self.slopes[ids]).sum(axis=1)))
        directions = np.column_stack((np.broadcast_to(d[:2], (len(ids), 2)), d[2]-(d[:2]*self.slopes[ids]).sum(axis=1)))
        limits = np.column_stack((self.half[ids], self.half[ids], np.full(len(ids), SUPPORT_HEIGHT_CM)))
        low, high = np.zeros(len(ids)), np.ones(len(ids))
        for axis in range(3):
            moving = np.abs(directions[:, axis]) > 1e-12
            outside = ~moving & (np.abs(origins[:, axis]) > limits[:, axis]+1e-9)
            high[outside] = -1
            ratios = np.zeros((len(ids), 2))
            ratios[moving, 0] = (-limits[moving, axis]-origins[moving, axis])/directions[moving, axis]
            ratios[moving, 1] = (limits[moving, axis]-origins[moving, axis])/directions[moving, axis]
            low[moving] = np.maximum(low[moving], ratios[moving].min(axis=1))
            high[moving] = np.minimum(high[moving], ratios[moving].max(axis=1))
        intervals = [(float(lo), float(hi), int(label)) for lo, hi, label in zip(low, high, self.label[ids]) if hi > lo]
        # Sweep interval endpoints; noncompliant/unknown overlap wins.
        events = [(0., -1, 0), (1., -1, 0)]
        for lo, hi, label in intervals:
            events.extend(((lo, label, 1), (hi, label, -1)))
        events.sort()
        active = [0, 0, 0]
        previous = compliant = unknown = 0.0
        for position, label, delta in events:
            width = position-previous
            if active[2]:
                pass
            elif active[0] or not active[1]:
                unknown += width
            else:
                compliant += width
            if label >= 0:
                active[label] += delta
            previous = position
        return compliant, unknown

@lru_cache(maxsize=1)
def _load(folder: str, modified_ns: int):
    return SocialNavMesh(Path(folder))

def trajectory_samples(rows):
    reject_legacy_metrics(rows)
    if not rows or rows[0].get("sample_kind") != "initial":
        raise MetricDataError("Missing initial public trajectory sample")
    times, poses = [], []
    for index, row in enumerate(rows):
        if row.get("pose_reference") != POSE_REFERENCE:
            raise MetricDataError("Missing or incompatible navigation coordinate reference")
        if (not isinstance(row.get("public_step"), int) or isinstance(row.get("public_step"), bool)
                or row["public_step"] != index or (index and row.get("sample_kind") != "executed")):
            raise MetricDataError("Missing/duplicate public execution samples")
        if "step" in row and row["step"] != index-1:
            raise MetricDataError("Trajectory step index differs from public execution sample")
        try:
            pose = np.asarray(row["robot_pose"][:3], dtype=float)
            timestamp = float(row["sim_time_s"])
        except (KeyError, TypeError, ValueError):
            raise MetricDataError("Missing XYZ trajectory or actual simulation timestamp") from None
        if pose.shape != (3,) or not np.isfinite(pose).all() or not np.isfinite(timestamp):
            raise MetricDataError("Nonfinite trajectory data")
        calibration = row.get("navigation_pose_calibration")
        if calibration is not None:
            from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose
            try:
                measured = navigation_reference_pose(row["physical_robot_pose"], {
                    "robot": {"navigation_pose_calibration": calibration}})
            except (KeyError, TypeError, ValueError) as error:
                raise MetricDataError("Invalid physical/navigation pose calibration") from error
            if not np.allclose(pose, measured[:3], rtol=0, atol=1e-8):
                raise MetricDataError("Navigation pose differs from measured physical pose")
        if (not index and abs(timestamp) > 1e-6) or (index and timestamp <= times[-1]):
            raise MetricDataError("Simulation timestamps must start at zero and strictly increase")
        clock = row.get("simulation_clock")
        if clock is not None:
            if not isinstance(clock, dict) or "timestamp_s" not in clock:
                raise MetricDataError("Malformed native simulation clock record")
            try:
                actual = float(clock["timestamp_s"])
            except (TypeError, ValueError):
                raise MetricDataError("Invalid native simulation clock timestamp") from None
            if not np.isfinite(actual) or abs(actual-timestamp) > 1e-5:
                raise MetricDataError("Trajectory timestamp differs from native simulation clock")
        poses.append(pose)
        times.append(timestamp)
    return np.asarray(poses), np.asarray(times)

def score_social_navmesh_trajectory(rows, *, scene_category, map_id, success, social_navmesh_root=None):
    poses, times = trajectory_samples(rows)
    category = str(scene_category).lower()
    if category not in {"indoor", "outdoor", "mixed"}:
        raise MetricDataError(f"Unknown scene category {scene_category}")
    mesh = None
    source = "indoor_no_extra_social_constraints"
    if category != "indoor":
        if social_navmesh_root is None:
            raise MetricDataError("Missing Social NavMesh root")
        folder = Path(social_navmesh_root) / map_id
        try:
            mesh = _load(str(folder.resolve()), (folder / "surface.npz").stat().st_mtime_ns)
        except (OSError, ValueError, KeyError) as exc:
            raise MetricDataError(f"Cannot evaluate Social NavMesh {folder}: {exc}") from exc
        source = str(folder)
    total_d = compliant_d = unknown_d = total_t = compliant_t = unknown_t = 0.0
    for i, (a, b) in enumerate(zip(poses, poses[1:])):
        distance, dt = float(np.linalg.norm(b-a)), float(times[i+1]-times[i])
        fraction, unknown = (1., 0.) if mesh is None else mesh.fractions(a, b)
        total_d += distance
        total_t += dt
        compliant_d += fraction*distance
        compliant_t += fraction*dt
        unknown_d += unknown*distance
        unknown_t += unknown*dt
    # Zero-distance raw compliance is undefined outdoors. Failure still scores
    # zero; success without movement cannot receive an invented distance ratio.
    raw_d = 1. if mesh is None else compliant_d/total_d if total_d else None
    raw_t = 1. if mesh is None else compliant_t/total_t if total_t else None
    if success and (raw_d is None or raw_t is None):
        raise MetricDataError("Successful outdoor/mixed trajectory has zero distance or duration")
    return {"DCR": raw_d if success else 0., "TCR": raw_t if success else 0.,
            "raw_DCR": raw_d, "raw_TCR": raw_t,
            "DCR_status": "computed", "TCR_status": "computed",
            "social_navmesh_source": source, "social_navmesh_support_height_cm": SUPPORT_HEIGHT_CM,
            "compliance_distance_cm": compliant_d, "valid_distance_cm": total_d,
            "compliance_time_s": compliant_t, "valid_time_s": total_t,
            "unknown_distance_cm": unknown_d, "unknown_time_s": unknown_t}
