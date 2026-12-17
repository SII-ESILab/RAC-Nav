import cv2
import numpy as np


class DepthVisualizer:
    def __init__(self, min_cm=30.0, max_cm=1800.0, mode="adaptive_near"):
        self.min_cm = float(min_cm)
        self.max_cm = float(max_cm)
        self.mode = mode

    def visualize(self, depth):
        depth = np.asarray(depth, dtype=np.float32).squeeze()
        valid = np.isfinite(depth) & (depth > 0) & (depth < 65000)
        if self.mode == "adaptive_near" and valid.any():
            lo = max(self.min_cm, float(np.percentile(depth[valid], 2)))
            hi = min(self.max_cm, float(np.percentile(depth[valid], 95)))
            if hi <= lo + 1e-3:
                hi = lo + 1.0
        else:
            lo, hi = self.min_cm, self.max_cm
        scaled = np.zeros_like(depth, dtype=np.uint8)
        if valid.any():
            clipped = np.clip(depth[valid], lo, hi)
            scaled[valid] = np.uint8((1.0 - (clipped - lo) / (hi - lo)) * 255.0)
        color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
        color[~valid] = 0
        return color
