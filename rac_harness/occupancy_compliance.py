"""v3 scoring from released Social Occupancy, never from planning NavMesh."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .metric_contract import MetricDataError, POSE_REFERENCE
from .social_compliance import trajectory_samples

NEGATIVE_SOURCES = ("observed", "uncovered", "outside", "height_unmatched", "height_ambiguous")
IDENTICAL_SUPPORT_RULE = "identical_support_and_label_v1"
OBSERVED_SUPPORT_RULE = "observed_support_consensus_v1"
SURFACE_RASTER_MODE = "surface_xyz_semantic_raster_v1"


class SocialOccupancy:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = m = json.loads((self.folder / "manifest.json").read_text())
        if (m.get("schema_version") != "benchmark_social_occupancy_v2"
                or m.get("coordinate_frame") != "UE world centimeters"
                or m.get("pose_reference") != POSE_REFERENCE
                or m.get("footprint", {}).get("radius_cm") != 42
                or m.get("scoring_rule") != "uncovered_as_noncompliant_v1"
                or m.get("status") != "ready"):
            raise MetricDataError("Incompatible Social Occupancy manifest")
        self.category = m["scene_category"]
        query = m["height_query"]
        self.surface_raster = self.category == "mixed" and query.get("mode") == SURFACE_RASTER_MODE
        self.layers = []
        files = m.get("data_files", [m.get("data_file", "social_occupancy.npz")])
        for name in files:
            with np.load(self.folder / name, allow_pickle=False) as data:
                row = {key: np.asarray(data[key]) for key in data.files}
            boundary = row["boundary_cm"]
            if boundary.shape != (4,) or not np.isfinite(boundary).all() or boundary[2] <= boundary[0] or boundary[3] <= boundary[1]:
                raise MetricDataError("Invalid occupancy boundary")
            if self.category == "mixed":
                xyz = row["support_actor_xyz_cm" if self.surface_raster else "positive_actor_xyz_cm"]
                if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all() or not len(xyz):
                    raise MetricDataError("Invalid positive occupancy surface")
                row["tree"] = cKDTree(xyz)
            if self.category != "mixed" or self.surface_raster:
                for key in ("score_target", "source_observed_mask"):
                    if row[key].ndim == 3 and row[key].shape[0] == 1:
                        row[key] = row[key][0]
                if row["score_target"].ndim != 2 or row["source_observed_mask"].shape != row["score_target"].shape:
                    raise MetricDataError("Invalid occupancy raster")
                if not np.isin(row["score_target"], [0, 1]).all():
                    raise MetricDataError("Nonbinary occupancy scoring labels")
                if not np.isin(row["source_observed_mask"], [0, 1]).all():
                    raise MetricDataError("Nonbinary occupancy observation mask")
                if self.surface_raster and np.any((row["score_target"] == 1) & ~row["source_observed_mask"].astype(bool)):
                    raise MetricDataError("Positive surface labels require observed semantics")
                if not np.isfinite(row["grid_cm"]) or float(row["grid_cm"]) <= 0:
                    raise MetricDataError("Invalid occupancy grid resolution")
                if self.category == "indoor" and row["support_height_cm"].shape != row["score_target"].shape:
                    raise MetricDataError("Missing per-cell indoor support height")
            self.layers.append(row)
        if self.category not in {"outdoor", "indoor", "mixed"} or not self.layers:
            raise MetricDataError("Unknown or empty occupancy category")
        self.overlap_rule = query.get("overlap_rule", "reject_ambiguous_v1")
        if self.overlap_rule not in {"reject_ambiguous_v1", IDENTICAL_SUPPORT_RULE, OBSERVED_SUPPORT_RULE}:
            raise MetricDataError("Unknown occupancy overlap rule")
        if self.category != "indoor" and self.overlap_rule != "reject_ambiguous_v1":
            raise MetricDataError("Support overlap rule requires indoor assets")
        if self.category == "indoor" and (query.get("mode") != "support_height" or float(query["tolerance_cm"]) != 35):
            raise MetricDataError("Indoor height match must use 35cm")
        if self.category == "mixed" and (query.get("mode") not in {"surface_xyz_positive_only", SURFACE_RASTER_MODE} or float(query["query_radius_cm"]) != 10):
            raise MetricDataError("Mixed occupancy must use 10cm XYZ radius")
        if self.category == "outdoor" and query.get("mode") != "single_xy":
            raise MetricDataError("Outdoor occupancy must use single XY")

    @staticmethod
    def index(row, point):
        x0, y0, x1, y1 = row["boundary_cm"]
        x, y = point[:2]
        # Source rows descend from y_max; both axes use half-open bins.
        if not (x0 <= x < x1 and y0 < y <= y1):
            return None
        col = int(np.floor((x-x0)/float(row["grid_cm"])))
        line = int(np.floor((y1-y)/float(row["grid_cm"])))
        if line >= row["score_target"].shape[0] or col >= row["score_target"].shape[1]:
            return None
        return line, col

    def classify(self, point):
        if self.category == "mixed":
            row = self.layers[0]
            if row["tree"].query(point[:3])[0] <= 10. + 1e-9:
                if not self.surface_raster:
                    return "compliant"
                index = self.index(row, point)
                if index is None:
                    return "outside"
                if row["score_target"][index] == 1:
                    return "compliant"
                return "observed" if row["source_observed_mask"][index] else "uncovered"
            x0, y0, x1, y1 = row["boundary_cm"]
            return "uncovered" if x0 <= point[0] < x1 and y0 < point[1] <= y1 else "outside"
        in_domain, matches = False, []
        for row in self.layers:
            index = self.index(row, point)
            if index is None:
                continue
            in_domain = True
            if self.category == "indoor":
                height = float(row["support_height_cm"][index])
                actor_support = float(point[2])-float(self.manifest["height_query"]["actor_to_support_cm"])
                if not np.isfinite(height) or abs(height-actor_support) > 35.:
                    continue
            matches.append((row, index))
        if not in_domain:
            return "outside"
        if not matches:
            return "height_unmatched"
        if len(matches) != 1:
            if self.overlap_rule == "reject_ambiguous_v1":
                return "height_ambiguous"
            heights = [float(row["support_height_cm"][index]) for row, index in matches]
            labels = {(int(row["score_target"][index]), bool(row["source_observed_mask"][index]))
                      for row, index in matches}
            if self.overlap_rule == OBSERVED_SUPPORT_RULE:
                # A 10-micrometre equality tolerance only identifies duplicate support estimates.
                known = {label for label, observed in labels if observed}
                if np.ptp(heights) > 1e-3 or (1, False) in labels or len(known) > 1:
                    return "height_ambiguous"
                if not known:
                    return "uncovered"
                return "compliant" if known == {1} else "observed"
            # Only explicitly versioned assets can identify duplicate annotations.
            if np.ptp(heights) > 1e-5 or len(labels) != 1:
                return "height_ambiguous"
        row, index = matches[0]
        if row["score_target"][index] == 1:
            return "compliant"
        return "observed" if row["source_observed_mask"][index] else "uncovered"

    def fractions(self, start, end):
        a, b = np.asarray(start[:3], dtype=float), np.asarray(end[:3], dtype=float)
        delta = b-a
        cuts = [0., 1.]
        if self.category != "outdoor":
            cuts.extend(np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(delta)/5.)))+1))
        if self.category != "mixed" or self.surface_raster:
            # Exact XY cell crossings, then <=5cm samples for support matching.
            for row in self.layers:
                x0, y0, x1, y1 = row["boundary_cm"]
                spacing = float(row["grid_cm"])
                for axis, lo, hi in ((0, x0, x1), (1, y0, y1)):
                    if abs(delta[axis]) > 1e-12:
                        low = max(lo, min(a[axis], b[axis]))
                        high = min(hi, max(a[axis], b[axis]))
                        edges = lo + spacing*np.arange(max(0, int(np.ceil((low-lo)/spacing))), int(np.floor((high-lo)/spacing))+1)
                        cuts.extend(((edges-a[axis])/delta[axis]).tolist())
        cuts = np.unique(np.clip(cuts, 0, 1))
        fractions = dict.fromkeys(("compliant", *NEGATIVE_SOURCES), 0.)
        for lo, hi in zip(cuts, cuts[1:]):
            fractions[self.classify(a+(.5*(lo+hi))*delta)] += float(hi-lo)
        return fractions


@lru_cache(maxsize=8)
def _load(folder, signature):
    return SocialOccupancy(folder)


def score_occupancy_trajectory(rows, *, scene_category, map_id, success, social_occupancy_root):
    poses, times = trajectory_samples(rows)
    folder = Path(social_occupancy_root) / map_id
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        files = [folder / "manifest.json", *[folder / name for name in manifest.get("data_files", [manifest.get("data_file", "social_occupancy.npz")])]]
        asset = _load(str(folder.resolve()), tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files))
    except (OSError, ValueError, KeyError) as error:
        raise MetricDataError(f"Cannot score Social Occupancy {folder}: {error}") from error
    if asset.category != str(scene_category).lower() or asset.manifest["map_id"] != map_id:
        raise MetricDataError("Occupancy map/category mismatch")
    distances = dict.fromkeys(("compliant", *NEGATIVE_SOURCES), 0.)
    durations = distances.copy()
    total_d = total_t = 0.
    for i, (a, b) in enumerate(zip(poses, poses[1:])):
        distance = float(np.linalg.norm(b-a))
        duration = float(times[i+1]-times[i])
        for label, fraction in asset.fractions(a, b).items():
            distances[label] += distance*fraction
            durations[label] += duration*fraction
        total_d += distance
        total_t += duration
    raw_d = distances["compliant"]/total_d if total_d else None
    raw_t = durations["compliant"]/total_t if total_t else None
    unknown_d = sum(distances[k] for k in NEGATIVE_SOURCES if k != "observed")
    unknown_t = sum(durations[k] for k in NEGATIVE_SOURCES if k != "observed")
    if success and (raw_d is None or raw_t is None):
        raise MetricDataError("Successful trajectory has zero distance or simulation duration")
    return {"DCR": raw_d if success else 0., "TCR": raw_t if success else 0.,
            "raw_DCR": raw_d, "raw_TCR": raw_t, "DCR_status": "computed", "TCR_status": "computed",
            "raw_DCR_upper_bound": (distances["compliant"]+unknown_d)/total_d if total_d else None,
            "raw_TCR_upper_bound": (durations["compliant"]+unknown_t)/total_t if total_t else None,
            "social_occupancy_source": str(folder), "social_navmesh_source": "not_used_for_v3_scoring",
            "social_navmesh_support_height_cm": 35., "compliance_distance_cm": distances["compliant"],
            "compliance_time_s": durations["compliant"], "valid_distance_cm": total_d, "valid_time_s": total_t,
            "unknown_distance_cm": unknown_d,
            "unknown_time_s": unknown_t,
            "noncompliant_distance_by_source_cm": {k: distances[k] for k in NEGATIVE_SOURCES},
            "noncompliant_time_by_source_s": {k: durations[k] for k in NEGATIVE_SOURCES}}
