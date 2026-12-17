import cv2

from rac_harness.simulation.utils.geometry import ensure_bgr


def label_image(image, label):
    out = ensure_bgr(image).copy()
    cv2.putText(out, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def make_grid_2x2(capture, overlay_text=None):
    first = ensure_bgr(capture["first_rgb"])
    height, width = first.shape[:2]
    tiles = [
        label_image(first, "first RGB"),
        label_image(cv2.resize(ensure_bgr(capture["depth_vis"]), (width, height)), "depth"),
        label_image(cv2.resize(ensure_bgr(capture["semantic_vis"]), (width, height)), "semantic"),
        label_image(cv2.resize(ensure_bgr(capture["third_rgb"]), (width, height)), "third RGB"),
    ]
    top = cv2.hconcat(tiles[:2])
    bottom = cv2.hconcat(tiles[2:])
    grid = cv2.vconcat([top, bottom])
    if overlay_text:
        cv2.putText(grid, overlay_text, (14, grid.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(grid, overlay_text, (14, grid.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return grid


class Viewer2x2:
    def __init__(self, enabled=True, window_name="downtown_west_pointgoal"):
        self.enabled = bool(enabled)
        self.window_name = window_name
        if self.enabled:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

    def show(self, grid):
        if not self.enabled:
            return None
        cv2.imshow(self.window_name, grid)
        return cv2.waitKey(1) & 0xFF

    def close(self):
        if self.enabled:
            cv2.destroyWindow(self.window_name)
