"""Normalize published surface schemas into explicit evaluator metadata.

Only candidate metadata is written. Existing coordinates, semantic masks and
graphs remain untouched. Old producer provenance supplies missing grid spacing;
no spacing is inferred from proximity, which could bridge absent cells.
"""
import copy
import json
from pathlib import Path
from rac_navbench.storage_paths import resolve_recording_path
import numpy as np
from .metric_contract import MetricDataError

def normalize_manifest(folder: Path):
    folder = resolve_recording_path(folder)
    result = copy.deepcopy(json.loads((folder / "manifest.json").read_text()))
    with np.load(folder / "surface.npz", allow_pickle=False) as data:
        keys = set(data.files)
    if "actor_xyz_cm" not in keys or not {"social_compliant", "mocc_compliant"} & keys:
        raise MetricDataError(f"No actor coordinates/social mask in {folder}")
    model = {"surface_model": "published_normal" if "normal" in keys else "horizontal_at_actor_xyz",
             "vertical_support_band_cm": 35.,
             "semantic_mask_field": "social_compliant" if "social_compliant" in keys else "mocc_compliant"}
    if "sample_spacing_cm" not in keys:
        provenance = folder
        if result.get("source_navmesh"):
            provenance = resolve_recording_path(result["source_navmesh"])
        parent = json.loads((provenance / "manifest.json").read_text())
        config = parent.get("config", {})
        spacing = config.get("voxel_cm")
        if spacing is None or float(spacing) <= 0:
            raise MetricDataError(f"No explicit producer grid spacing in {provenance}")
        model["default_sample_spacing_cm"] = float(spacing)
        model["spacing_source_manifest"] = str(provenance / "manifest.json")
        patch = parent.get("coverage_patch") or parent.get("patch_config")
        if patch and float(patch["voxel_cm"]) != float(spacing):
            if "source_node_ids" not in keys:
                raise MetricDataError("Mixed-resolution source requires preserved source node IDs")
            count = int(patch.get("added_nodes", parent.get("added_nodes", 0)))
            if count <= 0:
                raise MetricDataError("Mixed-resolution source lacks patch inventory")
            model["spacing_patch"] = {"first_source_node_id": int(parent["nodes"])-count,
                                      "sample_spacing_cm": float(patch["voxel_cm"])}
    result.update(coordinate_units="UE world centimeters", evaluation_surface=model)
    # A verified semantic intersection or the explicit Indoor policy supplies
    # this field; never reclassify raw physical data as a social intersection.
    result["social_constraints_embedded"] = bool(result.get("social_constraints_embedded") or result.get("semantic_mocc_checked"))
    return result

def materialize_metadata(source_root, output_root, map_ids):
    output_root.mkdir(parents=True, exist_ok=False)
    for map_id in sorted(map_ids):
        source = source_root / map_id
        manifest = normalize_manifest(source)
        target = output_root / map_id
        target.mkdir()
        (target / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
        (target / "surface.npz").symlink_to((source / "surface.npz").resolve())
    return str(output_root.resolve())
