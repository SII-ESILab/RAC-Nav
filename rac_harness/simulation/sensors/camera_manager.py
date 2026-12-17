import time
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path

import cv2
import numpy as np
from rac_navbench.vln.rgb_backends import (RELEASE_RGB_PROFILE,
    RELEASE_RGB_PROFILES, enable_mvrc, initialize_release_rgb, transient_mvrc_rgb, transient_histogram_rgb)

from rac_harness.simulation.sensors.depth_visualizer import DepthVisualizer
from rac_harness.simulation.sensors.semantic_visualizer import SemanticVisualizer
from rac_harness.simulation.presentation_contracts import LOCAL_TOPDOWN_CAMERA_OFFSET_CM
from rac_harness.simulation.utils.geometry import ensure_bgr, pose_forward_right


class RGBDCaptureError(RuntimeError):
    """Raised after bounded frame-level RGB-D recovery is exhausted."""


class CameraManager:
    def __init__(self, sim_env, config):
        self.sim_env = sim_env
        self.config = config
        self._mvrc_camera = None
        self._histogram_camera = None
        sensor_cfg = config["sensors"]
        self.depth_visualizer = DepthVisualizer(
            sensor_cfg.get("depth_display_min", 30.0),
            sensor_cfg.get("depth_display_max", 1800.0),
        )
        self.semantic_visualizer = SemanticVisualizer(sensor_cfg.get("semantic_indices", {}))
        self.third_cam_id = int(sensor_cfg.get("third_person", {}).get("cam_id", 0))
        local_cfg = sensor_cfg.get("local_topdown", {})
        self.local_topdown_cam_id = int(local_cfg.get("cam_id", 0))

    @property
    def api(self):
        return self.sim_env.api

    def capture(self, obs=None, actors=None, robot_pose=None):
        if self.config["sensors"].get("synchronized_multiview", False):
            return self.capture_synchronized_multiview(robot_pose=robot_pose, actors=actors)
        return self.capture_legacy(obs=obs, actors=actors, robot_pose=robot_pose)

    def capture_legacy(self, obs=None, actors=None, robot_pose=None):
        """Capture the pre-existing separate-request view bundle.

        This remains available for A/B comparisons.  It is intentionally not
        used when ``synchronized_multiview`` is enabled because the individual
        requests can observe different world/camera states.
        """
        actors = actors or []
        cam_id = self.sim_env.robot_cam_id
        sensor_cfg = self.config["sensors"]
        if obs is not None:
            first_rgb = ensure_bgr(obs[self.sim_env.base_env.tracker_id])
        else:
            first_rgb = ensure_bgr(self.api.get_image(cam_id, "lit", "bmp"))
        depth = self.api.get_depth(cam_id)
        if sensor_cfg.get("first_person_semantic", True):
            mask = ensure_bgr(self.api.get_image(cam_id, "object_mask", "png"))
        else:
            height, width = first_rgb.shape[:2]
            mask = np.zeros((height, width, 3), dtype=np.uint8)
        third_rgb = self.capture_third_person(robot_pose=robot_pose)
        return self._package_capture(
            first_rgb,
            depth,
            mask,
            third_rgb,
            actors,
            capture_source="legacy_separate_requests",
            capture_timestamp=time.time(),
            semantic_enabled=sensor_cfg.get("first_person_semantic", True),
        )

    def capture_synchronized_multiview(self, robot_pose=None, actors=None):
        """Capture first-person RGB-D/mask and third-person RGB in one batch.

        The third-person camera is placed from the same robot pose used by the
        control step.  ``UnrealCv_API.get_img_batch`` then sends all image
        commands as one request, avoiding the old RGB -> depth -> mask -> third
        sequence.  This is a same-world-state bundle, not a claim of a
        renderer-level explicit frame tick; the actual camera pose and timing
        are returned for provenance.
        """
        actors = actors or []
        cam_id = int(self.sim_env.robot_cam_id)
        third_cam_id = int(self.third_cam_id)
        sensor_cfg = self.config["sensors"]
        local_cfg = sensor_cfg.get("local_topdown", {})
        local_topdown_enabled = bool(local_cfg.get("enabled", False))
        local_topdown_cam_id = int(self.local_topdown_cam_id)
        if cam_id == third_cam_id:
            raise ValueError(
                "Synchronized multiview requires distinct first and third camera IDs; "
                f"got {cam_id}"
            )
        if local_topdown_enabled and len({cam_id, third_cam_id, local_topdown_cam_id}) != 3:
            raise ValueError(
                "Synchronized local top-down requires a third distinct camera ID; "
                f"got first={cam_id}, third={third_cam_id}, local={local_topdown_cam_id}"
            )
        if not hasattr(self.api, "get_img_batch"):
            raise RuntimeError("UnrealCV client does not provide get_img_batch()")

        if robot_pose is None:
            robot_pose = self.sim_env.get_robot_pose()
        third_loc, third_rot = self._third_person_pose(robot_pose)
        self._set_camera_pose(third_cam_id, third_loc, third_rot)
        local_topdown_loc = local_topdown_rot = None
        if local_topdown_enabled:
            local_topdown_loc, local_topdown_rot = self._local_topdown_pose(robot_pose)
            self._set_camera_pose(
                local_topdown_cam_id, local_topdown_loc, local_topdown_rot
            )

        def request_factory():
            request = {
                cam_id: {
                    "lit": {"mode": "bmp", "inverse": False},
                    "depth": {"mode": "npy", "inverse": False},
                },
                third_cam_id: {
                    "lit": {"mode": "bmp", "inverse": False},
                },
            }
            if local_topdown_enabled:
                request[local_topdown_cam_id] = {
                    "lit": {"mode": "bmp", "inverse": False},
                }
            if sensor_cfg.get("first_person_semantic", True):
                request[cam_id]["object_mask"] = {
                    "mode": "png",
                    "inverse": False,
                }
            return request

        started = time.perf_counter()
        started_wall = time.time()
        required_images = [
            (cam_id, "lit", "rgb"),
            (cam_id, "depth", "depth"),
            (third_cam_id, "lit", "rgb"),
        ]
        if local_topdown_enabled:
            required_images.append((local_topdown_cam_id, "lit", "rgb"))
        if sensor_cfg.get("first_person_semantic", True):
            required_images.append((cam_id, "object_mask", "rgb"))
        result, capture_attempts = self._capture_validated_batch(
            request_factory,
            required_images=tuple(required_images),
            label="synchronized multiview",
        )
        first_rgb = ensure_bgr(result[cam_id]["lit"]["img"])
        depth = np.asarray(result[cam_id]["depth"]["img"], dtype=np.float32)
        third_rgb = ensure_bgr(result[third_cam_id]["lit"]["img"])
        local_topdown_rgb = (
            ensure_bgr(result[local_topdown_cam_id]["lit"]["img"])
            if local_topdown_enabled
            else None
        )
        finished = time.perf_counter()
        finished_wall = time.time()
        if "object_mask" in result[cam_id]:
            mask = ensure_bgr(result[cam_id]["object_mask"]["img"])
        else:
            height, width = first_rgb.shape[:2]
            mask = np.zeros((height, width, 3), dtype=np.uint8)

        capture = self._package_capture(
            first_rgb,
            depth,
            mask,
            third_rgb,
            actors,
            capture_source="synchronized_get_img_batch",
            capture_timestamp=finished_wall,
            semantic_enabled=sensor_cfg.get("first_person_semantic", True),
            local_topdown_rgb=local_topdown_rgb,
        )
        capture["capture_start_timestamp"] = started_wall
        capture["capture_end_timestamp"] = finished_wall
        capture["capture_duration_ms"] = (finished - started) * 1000.0
        capture["robot_pose"] = list(robot_pose)
        capture["third_camera_pose"] = list(third_loc) + list(third_rot)
        capture["third_camera_horizontal_fov_deg"] = float(
            sensor_cfg.get("third_person", {}).get("horizontal_fov_deg", 90.0)
        )
        capture["third_camera_id"] = third_cam_id
        capture["local_topdown_camera_pose"] = (
            list(local_topdown_loc) + list(local_topdown_rot)
            if local_topdown_loc is not None and local_topdown_rot is not None
            else None
        )
        capture["local_topdown_camera_horizontal_fov_deg"] = (
            float(local_cfg.get("horizontal_fov_deg", 90.0))
            if local_topdown_enabled
            else None
        )
        capture["local_topdown_camera_id"] = (
            local_topdown_cam_id if local_topdown_enabled else None
        )
        capture["first_camera_id"] = cam_id
        capture["capture_attempt_count"] = capture_attempts
        return capture

    def capture_synchronized_policy_rgbd(self):
        """Capture only the temporally aligned RGB-D inputs used by a policy.

        Periodic evaluation needs presentation-only third-person RGB and
        semantic masks for a sparse set of video frames.  Requesting those
        channels on every control step wastes renderer and socket bandwidth.
        This reduced batch preserves the exact first-camera RGB-D synchronization
        contract without producing presentation channels.
        """
        cam_id = int(self.sim_env.robot_cam_id)
        if not hasattr(self.api, "get_img_batch"):
            raise RuntimeError("UnrealCV client does not provide get_img_batch()")
        started = time.perf_counter()
        started_wall = time.time()
        result, capture_attempts = self._capture_validated_batch(
            lambda: {
                cam_id: {
                    "lit": {"mode": "bmp", "inverse": False},
                    "depth": {"mode": "npy", "inverse": False},
                },
            },
            required_images=(
                (cam_id, "lit", "rgb"),
                (cam_id, "depth", "depth"),
            ),
            label="policy RGB-D",
        )
        finished = time.perf_counter()
        finished_wall = time.time()
        return {
            "first_rgb": ensure_bgr(result[cam_id]["lit"]["img"]),
            "depth_raw": np.asarray(result[cam_id]["depth"]["img"], dtype=np.float32),
            "capture_source": ("paused_histogram_rgb_then_original_depth" if self._histogram_camera else
                               "paused_mvrc_rgb_then_original_depth" if self._mvrc_camera
                               else "synchronized_policy_rgbd_get_img_batch"),
            "rgb_capture_profile": self.config['sensors'].get('rgb_capture_profile'),
            "capture_start_timestamp": started_wall,
            "capture_end_timestamp": finished_wall,
            "capture_timestamp": finished_wall,
            "capture_duration_ms": (finished - started) * 1000.0,
            "capture_attempt_count": capture_attempts,
            "first_camera_id": cam_id,
            "policy_only": True,
        }

    def _capture_validated_batch(
        self,
        request_factory: Callable[[], dict],
        *,
        required_images: tuple[tuple[int, str, str], ...],
        label: str,
    ):
        """Capture one batch with bounded frame-level recovery.

        UnrealCV may return an error string where an encoded image is expected,
        or leave a dead receive thread after a socket loss.  Validation happens
        after decoding as well, and every retry uses a new client and a new
        request object so no decoded payload or queue state is reused.
        """
        sensor_cfg = self.config.get("sensors", {})
        max_attempts = max(1, int(sensor_cfg.get("rgbd_capture_max_attempts", 3)))
        retry_delay_s = max(
            0.0, float(sensor_cfg.get("rgbd_capture_retry_delay_s", 0.25))
        )
        failures = []
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                result = self._get_img_batch_with_raw_validation(request_factory())
                self._validate_batch_images(result, required_images)
                return result, attempt
            except Exception as exc:
                last_error = exc
                failures.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
                if attempt >= max_attempts:
                    break
                try:
                    self.sim_env.reconnect_unrealcv()
                except Exception as reconnect_exc:
                    failures.append(
                        f"reconnect {attempt}: {type(reconnect_exc).__name__}: "
                        f"{reconnect_exc}"
                    )
                    # The old socket may still hold responses from the failed
                    # image batch. A failed replacement must not fall through
                    # to another request on that disconnected/stale client.
                    raise RGBDCaptureError(
                        f"{label} capture recovery failed: {'; '.join(failures)}"
                    ) from reconnect_exc
                warnings.warn(
                    f"{label} capture failed; retrying current frame "
                    f"({attempt}/{max_attempts}): {exc}",
                    RuntimeWarning,
                )
                if retry_delay_s:
                    time.sleep(retry_delay_s)
        detail = "; ".join(failures)
        raise RGBDCaptureError(
            f"{label} capture failed after {max_attempts} attempts: {detail}"
        ) from last_error

    def _get_img_batch_with_raw_validation(self, request):
        """Validate UnrealCV wire responses before handing them to decoders."""
        api = self.api
        cam_id = int(self.sim_env.robot_cam_id)
        profile = self.config['sensors'].get('rgb_capture_profile')
        mvrc = profile == RELEASE_RGB_PROFILE
        first = request.get(cam_id, {})
        if profile in RELEASE_RGB_PROFILES and ('lit' in first or 'depth' in first):
            identity = (id(api.client), cam_id, self.sim_env.robot_name)
            if mvrc:
                if identity != self._mvrc_camera:
                    enable_mvrc(api.client, cam_id)
                    self._mvrc_camera = identity
                take_rgb = transient_mvrc_rgb
            else:
                if identity != self._histogram_camera:
                    settings = self.config['sensors']['rgb_map_settings']
                    initialize_release_rgb(api.client, settings['map_id'], [cam_id], profile=profile,
                                      rgb_profile=settings['rgb_profile'])
                    self._histogram_camera = identity
                take_rgb = transient_histogram_rgb
            rgb, self._rgb_record = take_rgb(
                api.client, cam_id, controlled_actor=self.sim_env.robot_name)
            # Flush RGB before metric depth; both 1.0 backends return RGB, this API uses BGR.
            first.pop('lit', None)
            wire = {key: views for key, views in request.items() if views}
            request.update(self._decode_img_batch(wire))
            request.setdefault(cam_id, {})['lit'] = {'img': np.ascontiguousarray(rgb[..., ::-1])}
            return request
        return self._decode_img_batch(request)

    def _decode_img_batch(self, request):
        api = self.api
        if not all(hasattr(api, name) for name in ("client", "decoder", "get_image")):
            # Lightweight test doubles and alternative backends may expose only
            # the high-level API; decoded validation still applies afterward.
            return api.get_img_batch(request)

        commands = []
        specifications = []
        for cam_id, views in request.items():
            for viewmode, options in views.items():
                mode = options["mode"]
                # 1.0 retains the tested TCP metric depth, not SDK auto-shared memory.
                command = (f'vget /camera/{cam_id}/{viewmode} {mode}'
                           if self.config['sensors'].get('rgb_capture_profile') in RELEASE_RGB_PROFILES
                           else api.get_image(cam_id, viewmode, mode, return_cmd=True))
                commands.append(command)
                specifications.append(
                    (cam_id, viewmode, mode, bool(options.get("inverse", False)))
                )

        responses = api.client.request(commands)
        if not isinstance(responses, list) or len(responses) != len(specifications):
            count = len(responses) if isinstance(responses, list) else "non-list"
            raise ValueError(
                f"UnrealCV returned {count} image responses for "
                f"{len(specifications)} requests"
            )

        for response, (cam_id, viewmode, mode, inverse) in zip(
            responses, specifications
        ):
            if not isinstance(response, (bytes, bytearray, memoryview)):
                preview = repr(response)
                if len(preview) > 160:
                    preview = preview[:157] + "..."
                raise TypeError(
                    f"camera={cam_id} viewmode={viewmode} mode={mode} returned "
                    f"{type(response).__name__} instead of image bytes: {preview}"
                )
            request[cam_id][viewmode]["img"] = api.decoder.decode_img(
                bytes(response), mode, inverse
            )
        return request

    @staticmethod
    def _validate_batch_images(result, required_images):
        if not isinstance(result, Mapping):
            raise TypeError(
                f"UnrealCV image batch must be a mapping, got {type(result).__name__}"
            )

        spatial_shapes = {}
        for cam_id, viewmode, image_kind in required_images:
            try:
                image = result[cam_id][viewmode]["img"]
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    f"missing UnrealCV image camera={cam_id} viewmode={viewmode}"
                ) from exc
            if not isinstance(image, np.ndarray):
                raise TypeError(
                    f"camera={cam_id} viewmode={viewmode} decoded to "
                    f"{type(image).__name__}, expected ndarray"
                )
            if image.size == 0 or image.ndim not in (2, 3):
                raise ValueError(
                    f"camera={cam_id} viewmode={viewmode} has invalid shape {image.shape}"
                )
            if image_kind == "rgb":
                if image.ndim == 3 and image.shape[2] not in (3, 4):
                    raise ValueError(
                        f"camera={cam_id} viewmode={viewmode} has invalid channels "
                        f"{image.shape}"
                    )
            elif image_kind == "depth":
                if not np.issubdtype(image.dtype, np.number):
                    raise TypeError(
                        f"camera={cam_id} depth dtype must be numeric, got {image.dtype}"
                    )
                if image.ndim == 3 and image.shape[2] != 1:
                    raise ValueError(f"camera={cam_id} depth has invalid shape {image.shape}")
                if not np.isfinite(image).any():
                    raise ValueError(f"camera={cam_id} depth contains no finite values")
            spatial_shapes.setdefault(cam_id, {})[viewmode] = image.shape[:2]

        for cam_id, views in spatial_shapes.items():
            if "lit" in views and "depth" in views and views["lit"] != views["depth"]:
                raise ValueError(
                    f"camera={cam_id} RGB/depth shape mismatch: "
                    f"{views['lit']} vs {views['depth']}"
                )

    def _package_capture(
        self,
        first_rgb,
        depth,
        mask,
        third_rgb,
        actors,
        capture_source,
        capture_timestamp,
        semantic_enabled=True,
        local_topdown_rgb=None,
    ):
        depth_array = np.asarray(depth, dtype=np.float32)
        depth_for_visualization = depth_array
        if depth_for_visualization.ndim == 3 and depth_for_visualization.shape[-1] == 1:
            depth_for_visualization = depth_for_visualization[..., 0]
        if semantic_enabled:
            semantic_index, semantic_rows = self.semantic_visualizer.build_index_png(mask, actors)
            semantic_class_vis = self.semantic_visualizer.colorize_index(semantic_index)
            if self.config["sensors"].get("viewer_semantic_mode", "object_mask") == "class_index":
                semantic_vis = semantic_class_vis
            else:
                semantic_vis = mask
        else:
            semantic_index = np.zeros(mask.shape[:2], dtype=np.uint8)
            semantic_class_vis = mask
            semantic_vis = mask
            semantic_rows = []
        return {
            "first_rgb": first_rgb,
            "depth_raw": depth_array,
            "depth_vis": self.depth_visualizer.visualize(depth_for_visualization),
            "object_mask": mask,
            "semantic_index": semantic_index,
            "semantic_vis": semantic_vis,
            "semantic_class_vis": semantic_class_vis,
            "third_rgb": third_rgb,
            "local_topdown_rgb": local_topdown_rgb,
            "semantic_rows": semantic_rows,
            "capture_source": ("paused_histogram_rgb_then_original_depth" if self._histogram_camera else
                               "paused_mvrc_rgb_then_original_depth" if self._mvrc_camera else capture_source),
            "rgb_capture_profile": self.config['sensors'].get('rgb_capture_profile'),
            "capture_timestamp": capture_timestamp,
        }

    def capture_depth(self):
        """Read policy depth through the same bounded recovery as RGB-D batches."""
        cam_id = int(self.sim_env.robot_cam_id)
        result, _attempts = self._capture_validated_batch(
            lambda: {cam_id: {"depth": {"mode": "npy", "inverse": False}}},
            required_images=((cam_id, "depth", "depth"),),
            label="policy depth",
        )
        return np.asarray(result[cam_id]["depth"]["img"], dtype=np.float32)

    def set_third_camera_id(self, cam_id):
        """Bind direct synchronized capture to an externally managed camera."""
        self.third_cam_id = int(cam_id)
        self.config.setdefault("sensors", {}).setdefault("third_person", {})["cam_id"] = self.third_cam_id

    def set_local_topdown_camera_id(self, cam_id):
        """Bind the synchronized robot-local presentation camera."""
        self.local_topdown_cam_id = int(cam_id)
        local_cfg = self.config.setdefault("sensors", {}).setdefault(
            "local_topdown", {}
        )
        local_cfg["cam_id"] = self.local_topdown_cam_id
        local_cfg["enabled"] = True

    def capture_third_person(self, robot_pose=None):
        if robot_pose is None:
            robot_pose = self.sim_env.get_robot_pose()
        loc, rot = self._third_person_pose(robot_pose)
        self._set_camera_pose(self.third_cam_id, loc, rot)
        try:
            return ensure_bgr(self.api.get_image(self.third_cam_id, "lit", "bmp"))
        except Exception:
            return np.zeros((self.sim_env.resolution[1], self.sim_env.resolution[0], 3), dtype=np.uint8)

    def capture_route_topdown_map(
        self,
        world_points_cm,
        output_path,
        *,
        horizontal_fov_deg=90.0,
        margin_cm=300.0,
        minimum_altitude_cm=1000.0,
    ):
        """Capture one real Unreal ``lit`` top-down image covering a route.

        This uses only the free presentation camera.  It never changes the
        robot camera or returns data to the policy.  The returned calibration
        is sufficient to reproject world-space start, goal, and trajectory
        points onto the saved raster during offline dashboard rendering.
        """
        points = np.asarray(world_points_cm, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
            raise ValueError("top-down route points must have shape (N, >=2), N >= 2")
        if points.shape[1] == 2:
            points = np.column_stack((points, np.zeros(points.shape[0], dtype=np.float64)))
        points = points[:, :3]
        points = points[np.isfinite(points).all(axis=1)]
        if points.shape[0] < 2:
            raise ValueError("top-down route has fewer than two finite world points")

        width, height = (int(self.sim_env.resolution[0]), int(self.sim_env.resolution[1]))
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid simulator resolution: {self.sim_env.resolution}")
        horizontal_fov_deg = float(np.clip(horizontal_fov_deg, 30.0, 120.0))
        tan_horizontal = np.tan(np.radians(horizontal_fov_deg) / 2.0)
        tan_vertical = tan_horizontal * float(height) / float(width)

        x_min, y_min = points[:, :2].min(axis=0)
        x_max, y_max = points[:, :2].max(axis=0)
        x_span = max(1.0, float(x_max - x_min))
        y_span = max(1.0, float(y_max - y_min))
        x_pad = max(float(margin_cm), 0.08 * x_span)
        y_pad = max(float(margin_cm), 0.08 * y_span)
        padded_x_span = x_span + 2.0 * x_pad
        padded_y_span = y_span + 2.0 * y_pad

        # At pitch=-90, yaw=-90 maps world X to the image's horizontal axis;
        # yaw=0 maps world Y to it. Pick the orientation that uses the 16:9
        # raster most efficiently and therefore retains more scene detail.
        altitude_yaw_minus_90 = max(
            padded_x_span / (2.0 * tan_horizontal),
            padded_y_span / (2.0 * tan_vertical),
        )
        altitude_yaw_zero = max(
            padded_y_span / (2.0 * tan_horizontal),
            padded_x_span / (2.0 * tan_vertical),
        )
        if altitude_yaw_minus_90 <= altitude_yaw_zero:
            yaw_deg = -90.0
            fitted_altitude = altitude_yaw_minus_90
            screen_axes = {"right": "+world_x", "down": "+world_y"}
        else:
            yaw_deg = 0.0
            fitted_altitude = altitude_yaw_zero
            screen_axes = {"right": "+world_y", "up": "+world_x"}
        altitude_cm = max(float(minimum_altitude_cm), float(fitted_altitude) * 1.05)
        center_x = 0.5 * float(x_min + x_max)
        center_y = 0.5 * float(y_min + y_max)
        camera_z = float(points[:, 2].max()) + altitude_cm
        location = [center_x, center_y, camera_z]
        rotation = [-90.0, yaw_deg, 0.0]

        camera_id = int(self.third_cam_id)
        old_fov = None
        try:
            if hasattr(self.api, "get_cam_fov"):
                old_fov = float(self.api.get_cam_fov(camera_id))
        except Exception:
            old_fov = None
        try:
            if hasattr(self.api, "set_cam_fov"):
                self.api.set_cam_fov(camera_id, horizontal_fov_deg)
            self._set_camera_pose(camera_id, location, rotation)
            measured_location = np.asarray(self.api.get_cam_location(camera_id, syns=False), dtype=float)
            measured_rotation = np.asarray(self.api.get_cam_rotation(camera_id, syns=False), dtype=float)
            measured_fov = float(self.api.get_cam_fov(camera_id))
            if (measured_location.shape != (3,) or measured_rotation.shape != (3,)
                    or not np.isfinite(np.r_[measured_location, measured_rotation, measured_fov]).all()
                    or np.max(np.abs(measured_location - location)) > 2.
                    or np.max(np.abs((measured_rotation - rotation + 180.) % 360. - 180.)) > .1
                    or abs(measured_fov - horizontal_fov_deg) > .01):
                raise RuntimeError("top-down camera pose/FOV readback differs from requested capture")
            # Static-map calibration must refer to this explicit camera response.
            response = self.api.client.request(f"vget /camera/{camera_id}/lit bmp")
            image = ensure_bgr(self.api.decoder.decode_img(response, "bmp", False))
        finally:
            if old_fov is not None and hasattr(self.api, "set_cam_fov"):
                try:
                    self.api.set_cam_fov(camera_id, old_fov)
                except Exception:
                    pass

        if image.ndim != 3 or image.shape[2] < 3:
            raise RuntimeError(f"invalid Unreal top-down image shape: {image.shape}")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), image[:, :, :3]):
            raise OSError(f"failed to save Unreal top-down map: {output_path}")
        return {
            "status": "captured",
            "source": "unrealcv_free_camera_lit_bmp",
            "presentation_only": True,
            "sent_to_policy": False,
            "camera_id": camera_id,
            "camera_pose_cm_pitch_yaw_roll_deg": measured_location.tolist() + measured_rotation.tolist(),
            "requested_camera_pose_cm_pitch_yaw_roll_deg": location + rotation,
            "camera_pose_readback_verified": True,
            "horizontal_fov_deg": measured_fov,
            "image_size_wh": [int(image.shape[1]), int(image.shape[0])],
            "route_bounds_world_xy_cm": [
                float(x_min), float(x_max), float(y_min), float(y_max),
            ],
            "fit_margin_cm": float(margin_cm),
            "camera_altitude_above_route_max_cm": float(altitude_cm),
            "projection": "pinhole_world_xyz_using_logged_camera_pose",
            "screen_axes": screen_axes,
            "capture_timestamp": time.time(),
        }

    def _third_person_pose(
        self,
        robot_pose,
    ):
        third_cfg = self.config["sensors"].get("third_person", {})
        offset = np.asarray(third_cfg.get("offset", [-260.0, 0.0, 95.0]), dtype=np.float32)
        rot_offset = third_cfg.get("rotation", [0.0, -8.0, 0.0])
        forward, right, yaw = pose_forward_right(robot_pose)
        loc = np.asarray(robot_pose[:3], dtype=np.float32)
        loc = loc + forward * offset[0] + right * offset[1] + np.array([0.0, 0.0, offset[2]], dtype=np.float32)
        # UnrealCV camera rotation convention used in existing scripts is pitch, yaw, roll.
        rot = [float(rot_offset[1]), float(yaw), float(rot_offset[2])]
        return [float(v) for v in loc.tolist()], rot

    def _local_topdown_pose(self, robot_pose):
        """Return a live overhead pose with robot-forward fixed to image-up."""
        local_cfg = self.config["sensors"].get("local_topdown", {})
        offset = np.asarray(
            local_cfg.get("offset", LOCAL_TOPDOWN_CAMERA_OFFSET_CM),
            dtype=np.float32,
        )
        forward, right, yaw = pose_forward_right(robot_pose)
        loc = np.asarray(robot_pose[:3], dtype=np.float32)
        loc = (
            loc
            + forward * offset[0]
            + right * offset[1]
            + np.asarray([0.0, 0.0, offset[2]], dtype=np.float32)
        )
        # Pitch -90 looks vertically down. Matching camera yaw to robot yaw
        # makes robot-forward project toward the top of the image.
        rot = [-90.0, float(yaw), 0.0]
        return [float(value) for value in loc.tolist()], rot

    def _set_camera_pose(self, cam_id, location, rotation):
        if hasattr(self.api, "set_cam_location"):
            self.api.set_cam_location(cam_id, location)
            self.api.set_cam_rotation(cam_id, rotation)
            return
        x, y, z = location
        pitch, yaw, roll = rotation
        self.api.client.request(f"vset /camera/{cam_id}/location {x} {y} {z}", -1)
        self.api.client.request(f"vset /camera/{cam_id}/rotation {pitch} {yaw} {roll}", -1)
