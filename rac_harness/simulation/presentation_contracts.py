"""Single-source camera and dashboard contracts for evaluation artifacts."""

DASHBOARD_VERSION = "p13_five_panel_dashboard_v14_two_plus_three"
DASHBOARD_LAYOUT = "two_policy_inputs_above_three_scene_views"
DASHBOARD_PANELS = (
    "first_person_rgb_with_prediction",
    "depth",
    "third_person_rgb",
    "live_robot_topdown_rgb_with_prediction",
    "route_bev",
)

# CameraManager interprets offsets as robot-relative forward/right/up cm and
# rotations as roll/pitch/yaw offsets before converting to Unreal's convention.
X_NAVDP_PRESENTATION_CAMERA_OFFSET_CM = (-250.0, 0.0, 140.0)
X_NAVDP_PRESENTATION_CAMERA_ROTATION_DEG = (0.0, -18.0, 0.0)

# The 6.5 m height and 1.2 m forward offset keep the model's approximately
# 6 m prediction envelope visible at 640x360 without the old 2.5 m shift.
LOCAL_TOPDOWN_CAMERA_OFFSET_CM = (120.0, 0.0, 650.0)
LOCAL_TOPDOWN_CAMERA_HORIZONTAL_FOV_DEG = 110.0
