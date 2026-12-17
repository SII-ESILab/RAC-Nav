import cv2
import numpy as np

from rac_harness.simulation.utils.geometry import color_match_mask


DEFAULT_INDEX_COLORS = {
    0: (0, 0, 0),
    1: (30, 140, 255),
    2: (60, 220, 90),
    3: (240, 80, 60),
    4: (220, 180, 50),
    5: (230, 70, 220),
}


class SemanticVisualizer:
    def __init__(self, semantic_indices=None, index_colors=None, tolerance=3):
        self.semantic_indices = semantic_indices or {}
        self.index_colors = dict(DEFAULT_INDEX_COLORS)
        if index_colors:
            self.index_colors.update({int(k): tuple(v) for k, v in index_colors.items()})
        self.tolerance = int(tolerance)

    def build_index_png(self, mask, actors):
        mask = np.asarray(mask)
        index = np.zeros(mask.shape[:2], dtype=np.uint8)
        rows = []
        for actor in actors:
            kind = actor.get("kind", "unknown")
            sem_index = int(self.semantic_indices.get(kind, 0))
            actor_mask, color_order = color_match_mask(mask, actor["color_rgb"], self.tolerance)
            index[actor_mask] = sem_index
            rows.append(
                {
                    "id": actor["name"],
                    "kind": kind,
                    "semantic_index": sem_index,
                    "mask_pixels": int(actor_mask.sum()),
                    "color_order": color_order,
                }
            )
        return index, rows

    def colorize_index(self, index):
        index = np.asarray(index, dtype=np.uint8)
        out = np.zeros((*index.shape, 3), dtype=np.uint8)
        for idx, color in self.index_colors.items():
            out[index == int(idx)] = np.asarray(color, dtype=np.uint8)
        return out

    def overlay_mask_colors(self, mask):
        return cv2.convertScaleAbs(np.asarray(mask)[:, :, :3])
