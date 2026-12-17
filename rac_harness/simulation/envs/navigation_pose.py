"""Map a Character center to the frozen benchmark navigation reference.

Released routes and occupancy surfaces use the original 96 cm half-height
Character center. Changing the collision body must not change that reference.
Control and cameras continue to use the measured physical Actor pose.
"""
import math

REFERENCE_CAPSULE_HALF_HEIGHT_CM = 96.0


def navigation_pose_calibration(physical_half_height_cm, *, wheel_box=False, ground_box=False):
    half = float(physical_half_height_cm)
    if not math.isfinite(half) or half <= 0:
        raise ValueError("navigation reference requires a measured capsule height")
    if ground_box:
        return {"reference": "ue_navigation_actor_cm", "box_center_above_floor_cm": half,
                "physical_to_navigation_z_cm": REFERENCE_CAPSULE_HALF_HEIGHT_CM-half,
                "source": "ground_following_box_center", "policy_and_camera_use_physical_pose": True}
    if wheel_box:
        return {"reference": "ue_navigation_actor_cm", "wheel_center_above_floor_cm": half,
                "physical_to_navigation_z_cm": REFERENCE_CAPSULE_HALF_HEIGHT_CM-half,
                "source": "measured_wheel_box_center", "policy_and_camera_use_physical_pose": True}
    return {
        "reference": "ue_navigation_actor_cm",
        "reference_capsule_half_height_cm": REFERENCE_CAPSULE_HALF_HEIGHT_CM,
        "physical_capsule_half_height_cm": half,
        "physical_to_navigation_z_cm": REFERENCE_CAPSULE_HALF_HEIGHT_CM - half,
        "source": "measured_collision_capsule_height",
        "policy_and_camera_use_physical_pose": True,
    }


def navigation_reference_pose(physical_pose, config):
    pose = [float(v) for v in physical_pose]
    calibration = config.get("robot", {}).get("navigation_pose_calibration")
    if calibration is None:
        return pose
    if calibration.get("source") == "ground_following_box_center":
        expected = navigation_pose_calibration(calibration["box_center_above_floor_cm"], ground_box=True)
    elif calibration.get("source") == "measured_wheel_box_center":
        expected = navigation_pose_calibration(calibration["wheel_center_above_floor_cm"], wheel_box=True)
    else:
        expected = navigation_pose_calibration(calibration["physical_capsule_half_height_cm"])
    if calibration != expected or len(pose) < 3 or not all(map(math.isfinite, pose)):
        raise ValueError("invalid measured navigation pose calibration")
    pose[2] += calibration["physical_to_navigation_z_cm"]
    return pose
