import math
from pathlib import Path

import cv2
import numpy as np


def as_vec3(point):
    arr = np.asarray(point, dtype=np.float32).reshape(-1)
    if arr.size < 3:
        raise ValueError(f"Expected xyz point, got {point!r}")
    return arr[:3]


def pose_forward_right(pose):
    yaw = float(pose[4])
    yaw_rad = math.radians(yaw)
    forward = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float32)
    right = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=np.float32)
    return forward, right, yaw


def yaw_to(from_point, to_point):
    delta = as_vec3(to_point) - as_vec3(from_point)
    return math.degrees(math.atan2(float(delta[1]), float(delta[0])))


def angle_diff_deg(target, current):
    diff = (float(target) - float(current) + 180.0) % 360.0 - 180.0
    return diff


def euclidean_distance(a, b, xy_only=False):
    av = as_vec3(a)
    bv = as_vec3(b)
    if xy_only:
        return float(np.linalg.norm(av[:2] - bv[:2]))
    return float(np.linalg.norm(av - bv))


def polyline_length(points):
    if len(points) < 2:
        return 0.0
    return float(sum(euclidean_distance(points[i - 1], points[i]) for i in range(1, len(points))))


def sample_polyline(points, interval):
    if not points:
        return []
    if len(points) == 1 or interval <= 0:
        return [list(map(float, points[0]))]
    samples = [as_vec3(points[0])]
    carry = 0.0
    last = as_vec3(points[0])
    for point in points[1:]:
        curr = as_vec3(point)
        segment = curr - last
        length = float(np.linalg.norm(segment))
        if length <= 1e-6:
            last = curr
            continue
        direction = segment / length
        dist = interval - carry
        while dist <= length:
            samples.append(last + direction * dist)
            dist += interval
        carry = interval - (dist - length)
        if carry >= interval:
            carry = 0.0
        last = curr
    if euclidean_distance(samples[-1], points[-1]) > 1e-3:
        samples.append(as_vec3(points[-1]))
    return [[float(v) for v in sample.tolist()] for sample in samples]


def offset_from_path_anchor(path, anchor_index, lateral, z_offset=0.0):
    anchor = as_vec3(path[anchor_index])
    if len(path) <= 1:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    elif anchor_index < len(path) - 1:
        direction = as_vec3(path[anchor_index + 1]) - anchor
    else:
        direction = anchor - as_vec3(path[anchor_index - 1])
    norm = float(np.linalg.norm(direction[:2]))
    if norm < 1e-6:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        direction = direction / max(1e-6, float(np.linalg.norm(direction)))
    right = np.array([-direction[1], direction[0], 0.0], dtype=np.float32)
    loc = anchor + right * float(lateral)
    loc[2] += float(z_offset)
    yaw = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    return [float(v) for v in loc.tolist()], float(yaw)


def ensure_bgr(image):
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[:, :, :3]
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), ensure_bgr(image))


def color_match_mask(mask, color_rgb, tolerance=3):
    arr = np.asarray(mask)[:, :, :3].astype(np.int16)
    rgb = np.asarray(color_rgb, dtype=np.int16)
    bgr = rgb[::-1]
    rgb_match = np.all(np.abs(arr - rgb) <= tolerance, axis=2)
    bgr_match = np.all(np.abs(arr - bgr) <= tolerance, axis=2)
    if int(bgr_match.sum()) > int(rgb_match.sum()):
        return bgr_match, "bgr"
    return rgb_match, "rgb"
