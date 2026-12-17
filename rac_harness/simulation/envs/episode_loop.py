from rac_harness.metric_contract import goal_success, POSE_REFERENCE, AlgorithmFailure
from rac_harness.simulation.envs.navigation_pose import navigation_reference_pose
import math
import signal
import time
from rac_harness.simulation.envs.dynamic_clock import with_dynamic_clock, control_step_seconds

from rac_harness.simulation.utils.geometry import angle_diff_deg, ensure_bgr, euclidean_distance, yaw_to
from rac_harness.simulation.visualization.viewer_2x2 import make_grid_2x2
from rac_harness.simulation.envs.unreal_hit import query_robot_unreal_hit
from rac_harness.performance import profile_episode
from rac_navbench.vln.rgb_backends import RELEASE_RGB_PROFILES


def _observation_elapsed(clock):
    """Use the measured paused-world timestamp when no readback was cached."""
    elapsed = clock.cached_elapsed()
    if elapsed is None:
        elapsed = clock.sample()['timestamp_s']
    elapsed = float(elapsed)
    if not math.isfinite(elapsed):
        raise RuntimeError('non-finite observation time')
    return elapsed


def _first_person_rgb_from_obs(obs, tracker_id):
    """Extract first-person RGB from obs, handling dict/list/array formats.

    Returns:
        BGR uint8 numpy array, or None if extraction fails.
    """
    if obs is None:
        return None
    try:
        # Dict-style obs (keyed by agent id)
        if isinstance(obs, dict):
            if tracker_id in obs:
                return ensure_bgr(obs[tracker_id])
            if obs:
                return ensure_bgr(next(iter(obs.values())))
            return None
        # List/array-style obs (indexed by tracker_id)
        if hasattr(obs, '__len__') and len(obs) > tracker_id:
            return ensure_bgr(obs[tracker_id])
        if hasattr(obs, '__len__') and len(obs) > 0:
            return ensure_bgr(obs[0])
        # Single image
        return ensure_bgr(obs)
    except Exception:
        return None


def _action_components(action):
    """Return a small explicit action record for step_data provenance."""
    record = {
        "raw": repr(action),
        "turn_cmd": None,
        "forward_cmd": None,
        "head_cmd": None,
        "animation_cmd": None,
        "category": "unknown",
    }
    try:
        move, head, animation = action
        turn_cmd, forward_cmd = move
        turn_value = float(turn_cmd)
        forward_value = float(forward_cmd)
        record.update({
            "turn_cmd": turn_value,
            "forward_cmd": forward_value,
            "head_cmd": int(head),
            "animation_cmd": int(animation),
        })
        stopped_turn = abs(turn_value) <= 1e-9
        stopped_forward = abs(forward_value) <= 1e-9
        if forward_value < -1e-9:
            category = "reverse"
        elif stopped_forward and stopped_turn:
            category = "stop"
        elif stopped_forward:
            category = "turn_only"
        elif stopped_turn:
            category = "forward"
        else:
            category = "forward_turn"
        record["category"] = category
    except Exception:
        pass
    return record


def stop_cpp_recorder_with_sigint_guard(cpp_recorder):
    """Prevent a second Ctrl+C from corrupting mp4 finalization."""

    old_handler = signal.getsignal(signal.SIGINT)
    interrupted = {"value": False}

    def _defer_sigint(_signum, _frame):
        interrupted["value"] = True
        print("Finalizing C++ recording; Ctrl+C deferred until videos are saved.")

    signal.signal(signal.SIGINT, _defer_sigint)
    try:
        return cpp_recorder.stop()
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if interrupted["value"]:
            print("C++ recording finalized after deferred Ctrl+C.")


@with_dynamic_clock
@profile_episode
def run_episode(
    sim,
    config,
    controller,
    camera,
    spawner,
    actors,
    episode,
    recorder,
    viewer,
    record_every=1,
    unpaced_fixed_tick=False,
    preview_every=5,
    agent_state_every=1,
    cpp_recorder=None,
    early_stop_checker=None,
    success_gate=None,
    performance=None,
    task_terminal=None,
):
    max_steps = int(config["episode"]["max_steps"])
    success_distance = float(config["episode"]["success_distance"])
    contact_stopper = None
    contact_profile = config["episode"].get("contact_stuck_body_profile")
    if contact_profile is not None:
        from rac_harness.contact_stuck import ContactStuckEarlyStopper
        contact_stopper = ContactStuckEarlyStopper(
            contact_profile, config["episode"].get("contact_stuck_dimensions_cm"),
            capsule_cm=config["episode"].get("contact_stuck_capsule_cm"))
    last_obs = None
    release_rgb = config['sensors'].get('rgb_capture_profile') in RELEASE_RGB_PROFILES
    gym_needs_release_rgb = release_rgb and getattr(controller, 'uses_gym_observations', True) is not False
    last_agent_states = []
    unreal_done_reported = False
    _diag_step_limit = 3  # log timing for first N steps

    def _diag_event(step, phase, elapsed_ms, **extra):
        """Log diagnostic event to console and recorder."""
        msg = f"  [diag] step={step} {phase} ({elapsed_ms:.0f}ms)"
        if extra:
            msg += " " + " ".join(f"{k}={v}" for k, v in extra.items())
        print(msg)
        if recorder is not None:
            recorder.log_event({
                "event": "controller_step_diagnostic",
                "step": step,
                "phase": phase,
                "elapsed_ms": round(elapsed_ms, 1),
                **extra,
            })

    metric_clock = getattr(spawner, "_runtime_clock", None)
    if task_terminal is not None and (metric_clock is None or recorder is None):
        raise ValueError('task-specific termination requires the public clock and recorder')
    if metric_clock is not None and recorder is not None:
        initial_pose = sim.get_robot_pose()
        initial_navigation_pose = navigation_reference_pose(initial_pose, config)
        initial_states, fresh = spawner.snapshot_states_incremental(0, 1)
        if not fresh:
            raise RuntimeError("Initial human snapshot is incomplete")
        initial_sample = {
            "sample_kind": "initial", "public_step": 0, "step": -1,
            "sim_time_s": 0.0, "pose_reference": POSE_REFERENCE,
            "robot_pose": initial_navigation_pose,
            "physical_robot_pose": list(initial_pose),
            "navigation_pose_calibration": config.get("robot", {}).get("navigation_pose_calibration"),
            "nearby_agents": spawner.annotate_activity_states(0, initial_states),
        }
        recorder.record_step_metadata(-1, initial_sample)
        if task_terminal is None and goal_success(initial_navigation_pose, episode["goal"]):
            return "success"
        if callable(getattr(controller, "set_initial_pose", None)):
            controller.set_initial_pose(initial_pose)
        if task_terminal is not None:
            terminal = task_terminal(initial_sample)
            if terminal is not None:
                return terminal
    for step in range(max_steps):
        performance.begin_step()
        if controller.should_quit():
            return "quit"
        if controller.should_reset():
            return "manual_reset"
        _dt0 = time.time()
        if step < _diag_step_limit:
            _diag_event(step, "before_get_action", 0)
        action_source = (
            controller.get_action_source()
            if hasattr(controller, "get_action_source")
            else controller.__class__.__name__
        )
        action = controller.get_action(last_obs)
        executed_action = _action_components(action)
        if executed_action["category"] == "unknown" or not all(math.isfinite(executed_action[k]) for k in ("turn_cmd", "forward_cmd")):
            raise AlgorithmFailure("Invalid/nonfinite public action")
        performance.mark("control")
        dynamic_clock = getattr(spawner, '_runtime_clock', None)
        gym_rgb_suppressed = False
        if dynamic_clock is not None:
            if not hasattr(sim, 'step_with_dynamic_clock'):
                raise RuntimeError('dynamic clock requires separate action and observation stepping')
            duration_s = control_step_seconds(config)
            gym_rgb_suppressed = (
                (getattr(controller, 'uses_gym_observations', True) is False or release_rgb)
                and getattr(sim, 'supports_optional_gym_rgb', False) is True
                and camera is not None
                and config['sensors'].get('synchronized_multiview', False)
                and callable(getattr(camera, 'capture_synchronized_multiview', None))
                and callable(getattr(camera, 'capture_synchronized_policy_rgbd', None))
            )
            intermediate_hook = None
            if float(getattr(controller, 'observation_dt_s', .1)) < duration_s:
                if not gym_rgb_suppressed or not callable(getattr(controller, 'observe_context', None)):
                    raise RuntimeError('Intermediate sensing requires an explicit synchronized policy consumer')
                def intermediate_hook(*, base, clock, elapsed_s, duration_s):
                    mid_pose = sim.get_robot_pose()
                    mid_states = spawner.snapshot_states()
                    # Authored activity commands follow actual world time at this
                    # extra observation boundary; scoring remains once per .1 s.
                    events = spawner._update_timed_activity_replays(
                        step, {state['id']: state for state in mid_states})
                    events.extend(spawner._activate_waiting_scripted_pedestrians(step))
                    if recorder is not None:
                        for event in events:
                            recorder.log_event(event)
                    capture = camera.capture_synchronized_policy_rgbd()
                    controller.observe_context(capture['depth_raw'], mid_pose, step,
                        rgb_bgr=capture['first_rgb'], sim_time_s=clock.cached_elapsed())
            if intermediate_hook is not None:
                obs, _reward, done, info = sim.step_with_dynamic_clock(
                    action, dynamic_clock, duration_s, capture_gym_rgb=False,
                    intermediate_sensing_hook=intermediate_hook)
            elif gym_rgb_suppressed:
                obs, _reward, done, info = sim.step_with_dynamic_clock(
                    action, dynamic_clock, duration_s, capture_gym_rgb=False)
            else:
                obs, _reward, done, info = sim.step_with_dynamic_clock(action, dynamic_clock, duration_s)
            if step == 0 and unpaced_fixed_tick:
                enable_unpaced = getattr(dynamic_clock, "enable_unpaced_fixed_tick", None)
                if not callable(enable_unpaced):
                    raise RuntimeError("unpaced fixed ticks require a calibrated native motion clock")
                pacing = enable_unpaced()
                if recorder is not None:
                    recorder.log_event({"event": "runtime_pacing_enabled", "step": step, **pacing})
        elif unpaced_fixed_tick:
            raise RuntimeError("unpaced fixed ticks require the native motion clock")
        else:
            obs, _reward, done, info = sim.step(action)
        # Track's relative-agent collision matrix is not a static-world contact
        # sensor. Query the player Blueprint hit flag once, immediately after
        # the control step, matching UnrealZoo Navigation and X-NavDP training.
        if dynamic_clock is not None and dynamic_clock.consolidated_readback_enabled:
            unreal_hit = query_robot_unreal_hit(
                sim, response=dynamic_clock.consolidated_hit_response())
        else:
            unreal_hit = query_robot_unreal_hit(sim)
        if step < _diag_step_limit:
            _diag_event(step, "after_sim_step", (time.time()-_dt0)*1000)
        performance.mark("simulation")
        robot_pose = robot_pose_from_step_info(sim, info)
        navigation_pose = navigation_reference_pose(robot_pose, config)
        if cpp_recorder is not None:
            if camera is not None and getattr(cpp_recorder, "follow_cam_id", None) is not None:
                camera.set_third_camera_id(cpp_recorder.follow_cam_id)
            cpp_recorder.update_follow_camera(robot_pose)
        last_obs = obs
        # XY distance is diagnostic; success additionally requires vertical consistency.
        goal_distance = math.hypot(
            float(robot_pose[0]) - float(episode["goal"][0]),
            float(robot_pose[1]) - float(episode["goal"][1]),
        )
        goal_bearing = angle_diff_deg(yaw_to(robot_pose[:3], episode["goal"]), robot_pose[4])
        teleop_timing = getattr(dynamic_clock, 'teleop_step_timing', None)
        snapshot_start = time.perf_counter() if teleop_timing is not None else None
        agent_states, snapshot_done = spawner.snapshot_states_incremental(step, max(1, int(agent_state_every)))
        if teleop_timing is not None:
            teleop_timing['agent_snapshot_s'] = time.perf_counter()-snapshot_start
        if snapshot_done:
            last_agent_states = agent_states
        performance.mark("state_readback")
        should_save_depth = (
            recorder is not None
            and config["recording"].get("save_depth_npy", True)
            and step % max(1, int(record_every)) == 0
        )
        should_show = viewer.enabled and step % max(1, int(preview_every)) == 0
        synchronized_capture = None
        presentation_capture = False
        wants_rgb = getattr(controller, "wants_rgb_context", False)
        supports_sensorless_context = bool(
            getattr(controller, "supports_sensorless_context_update", False)
        )
        # Asynchronous RGB-D policies capture only when the planner can consume
        # a new observation. Closed-loop control state is still updated below
        # on every simulator tick without manufacturing unused camera traffic.
        if camera is not None and (should_save_depth or should_show or wants_rgb or gym_needs_release_rgb):
            if config["sensors"].get("synchronized_multiview", False):
                if should_save_depth or should_show:
                    synchronized_capture = camera.capture_synchronized_multiview(
                        robot_pose=robot_pose,
                        actors=actors,
                    )
                    presentation_capture = True
                elif wants_rgb or gym_needs_release_rgb:
                    synchronized_capture = camera.capture_synchronized_policy_rgbd()
        if gym_rgb_suppressed and (wants_rgb or should_save_depth or should_show or gym_needs_release_rgb):
            if (synchronized_capture is None
                    or synchronized_capture.get('first_rgb') is None
                    or synchronized_capture.get('depth_raw') is None):
                raise RuntimeError('Suppressed Gym RGB requires a real synchronized RGB-D capture')
        if gym_needs_release_rgb:
            # Legacy controllers read last_obs on the next step; use these same pixels.
            obs[sim.base_env.tracker_id] = synchronized_capture['first_rgb']
        policy_error = None
        depth_for_ctrl = None
        try:
            # SocialNav controller: update context with fresh sensor data
            if hasattr(controller, 'update_context'):
                if dynamic_clock is not None and callable(getattr(controller, 'set_observation_time', None)):
                    controller.set_observation_time(_observation_elapsed(dynamic_clock))
                if synchronized_capture is not None:
                    depth_for_ctrl = synchronized_capture["depth_raw"]
                elif supports_sensorless_context and not wants_rgb:
                    depth_for_ctrl = None
                else:
                    depth_for_ctrl = camera.capture_depth() if camera is not None else None
                if step < _diag_step_limit:
                    _diag_event(step, "after_capture_depth", (time.time()-_dt0)*1000)
                receive_contact = getattr(controller, 'set_contact_sample', None)
                if callable(receive_contact):
                    receive_contact(unreal_hit)
                if depth_for_ctrl is not None or supports_sensorless_context:
                    # Pass RGB if controller wants it (e.g. semantic controller)
                    rgb_bgr = None
                    if synchronized_capture is not None:
                        rgb_bgr = synchronized_capture["first_rgb"]
                    elif wants_rgb and obs is not None:
                        rgb_bgr = _first_person_rgb_from_obs(
                            obs, getattr(sim.base_env, 'tracker_id', 0))
                    if step < _diag_step_limit:
                        _diag_event(step, "before_update_context", (time.time()-_dt0)*1000,
                                    rgb="ok" if rgb_bgr is not None else "None",
                                    wants_rgb=wants_rgb)
                    performance.mark("sensor_capture")
                    if wants_rgb or supports_sensorless_context:
                        controller.update_context(
                            depth_for_ctrl, robot_pose, agent_states, step,
                            rgb_bgr=rgb_bgr)
                    else:
                        controller.update_context(depth_for_ctrl, robot_pose, agent_states, step)
                if step < _diag_step_limit:
                    _diag_event(step, "after_update_context", (time.time()-_dt0)*1000)
            performance.mark("policy_update")
            if dynamic_clock is not None:
                dynamic_clock.wait_for_policy(controller, step, robot_pose)
            performance.mark("policy_wait")
        except AlgorithmFailure as exc:
            policy_error = exc
        dynamic_events = spawner.update_navigation(step, last_agent_states, states_fresh=snapshot_done)
        for event in dynamic_events:
            print_dynamic_event(event)
        if recorder is not None:
            for event in dynamic_events:
                recorder.log_event(event)
        performance.mark("crowd_update")
        capture = (
            synchronized_capture
            if should_show and synchronized_capture is not None
            else (camera.capture(obs, actors, robot_pose=robot_pose) if should_show else None)
        )
        grid = None
        overlay = (
            f"ep={episode['episode_id']} step={step} "
            f"goal={goal_distance / 100.0:.1f}m bearing={goal_bearing:+.0f}deg action={action}"
        )
        metric_agent_states = spawner.annotate_activity_states(step, last_agent_states)
        dynamic_supervision = None
        if any((actor.get("route") or {}).get("motion_mode") == "timed_activity_replay"
               for actor in getattr(spawner, "actors", [])):
            dynamic_supervision = spawner.dynamic_supervision_frame(
                step, last_agent_states,
                split=str(episode.get("split", "engineering_smoke")),
                base_episode_id=str(episode.get("base_episode_id", episode.get("episode_id", ""))),
                episode_id=str(episode.get("episode_id", "")),
                benchmark_level=str(episode.get("benchmark_level", "")),
                source_run_id=str(episode.get("source_run_id", "")),
            )
        step_data = {
            "timestamp": time.time(),
            "step": step,
            "gym_rgb_capture_suppressed": gym_rgb_suppressed,
            "robot_pose": navigation_pose,
            "physical_robot_pose": list(robot_pose),
            "navigation_pose_calibration": config.get("robot", {}).get("navigation_pose_calibration"),
            "action": repr(action),
            "executed_action": executed_action,
            "executed_action_source": action_source,
            "goal_distance": goal_distance,
            "goal_bearing_deg": goal_bearing,
            "collision_flags": info.get("metrics", {}).get("collision", []).tolist()
            if hasattr(info.get("metrics", {}).get("collision", []), "tolist")
            else [],
            "unreal_hit": unreal_hit,
            "nearest_human_distance": nearest_distance(navigation_pose, metric_agent_states, "human"),
            "nearest_vehicle_distance": nearest_distance(navigation_pose, metric_agent_states, "car"),
            "nearest_animal_distance": nearest_distance(navigation_pose, metric_agent_states, "animal"),
            "nearby_agents": metric_agent_states,
            "overlay_text": overlay,
        }
        if dynamic_supervision is not None:
            step_data["dynamic_supervision"] = dynamic_supervision
        if dynamic_clock is not None:
            step_data['simulation_clock'] = dynamic_clock.sample()
            step_data.update(sample_kind="executed", public_step=step+1,
                             sim_time_s=step_data['simulation_clock']['timestamp_s'],
                             pose_reference=POSE_REFERENCE)
        # Inject planner debug info if available
        planner_error = None
        if hasattr(controller, 'get_debug_info'):
            try:
                planner_debug = controller.get_debug_info()
            except AlgorithmFailure as exc:
                planner_error = exc
                planner_debug = None
            if planner_debug:
                step_data["planner"] = {
                    "action": planner_debug.get("action"),
                    "stg_angle": planner_debug.get("stg_angle"),
                    "stg_map_pos": planner_debug.get("stg_map_pos"),
                    "robot_yaw": planner_debug.get("robot_yaw"),
                    "angle_diff": planner_debug.get("angle_diff"),
                    "obstacle_count": planner_debug.get("obstacle_count"),
                    "fmm_distance": planner_debug.get("fmm_distance"),
                    "replan_count": planner_debug.get("replan_count"),
                    "final_goal_dist_cm": planner_debug.get("final_goal_dist_cm"),
                    "stuck_detected": planner_debug.get("stuck_detected"),
                    "forward_clear": planner_debug.get("forward_clear"),
                    "forward_max_obs": planner_debug.get("forward_max_obs"),
                    "forward_check_distance_cm": planner_debug.get("forward_check_distance_cm"),
                    "stg_search_radius_cells": planner_debug.get("stg_search_radius_cells"),
                    "avoidance_active": planner_debug.get("avoidance_active"),
                    "avoidance_turn": planner_debug.get("avoidance_turn"),
                    "avoidance_forward_steps": planner_debug.get("avoidance_forward_steps"),
                    "avoidance_consecutive_steps": planner_debug.get("avoidance_consecutive_steps"),
                    "progress_stuck": planner_debug.get("progress_stuck"),
                    "force_exit_avoidance": planner_debug.get("force_exit_avoidance"),
                    "collision_cooldown": planner_debug.get("collision_cooldown"),
                    "planning_time_ms": planner_debug.get("planning_time_ms"),
                    "fmm_unreachable": planner_debug.get("fmm_unreachable"),
                    "forward_blocked_distance_cm": planner_debug.get("forward_blocked_distance_cm"),
                    # New debug fields for frontier goal and around cost
                    "goal_was_snapped": planner_debug.get("goal_was_snapped"),
                    "snap_goal_dist_cm": planner_debug.get("snap_goal_dist_cm"),
                    "snap_goal_to_final_goal_dist_cm": planner_debug.get("snap_goal_to_final_goal_dist_cm"),
                    "stg_dist_cm": planner_debug.get("stg_dist_cm"),
                    "around_cost_enabled": planner_debug.get("around_cost_enabled"),
                    "around_cost_max": planner_debug.get("around_cost_max"),
                    "around_cost_mean": planner_debug.get("around_cost_mean"),
                    # New debug fields for collision_map and visited_map
                    "collision_map_cells": planner_debug.get("collision_map_cells"),
                    "visited_map_cells": planner_debug.get("visited_map_cells"),
                    # New debug fields for collision detection details
                    "collision_detected": planner_debug.get("collision_detected"),
                    "collision_displacement_cm": planner_debug.get("collision_displacement_cm"),
                    "low_forward_motion_count": planner_debug.get("low_forward_motion_count"),
                    "collision_width_cells": planner_debug.get("collision_width_cells"),
                    # New debug fields for collision diagnostics
                    "collision_mark_reason": planner_debug.get("collision_mark_reason"),
                    "collision_marked_cells_delta": planner_debug.get("collision_marked_cells_delta"),
                    "last_collision_step": planner_debug.get("last_collision_step"),
                    # New debug fields for frontier goal diagnostics
                    "robot_component_cells": planner_debug.get("robot_component_cells"),
                    "robot_component_max_dist_cm": planner_debug.get("robot_component_max_dist_cm"),
                    "frontier_candidates_far_count": planner_debug.get("frontier_candidates_far_count"),
                    "snap_fallback_reason": planner_debug.get("snap_fallback_reason"),
                    # RAC-Nav debug fields
                    "controller": planner_debug.get("controller"),
                    "waypoint_m": planner_debug.get("waypoint_m"),
                    "selected_angle_deg": planner_debug.get("selected_angle_deg"),
                    "action_source": planner_debug.get("action_source"),
                    "action_forward": planner_debug.get("action_forward"),
                    "action_turn": planner_debug.get("action_turn"),
                    "action_stop": planner_debug.get("action_stop"),
                    "point_count": planner_debug.get("point_count"),
                    "occ_ratio": planner_debug.get("occ_ratio"),
                    "free_ratio": planner_debug.get("free_ratio"),
                    "bev_unknown_ratio": planner_debug.get("unknown_ratio"),
                    "unknown_ratio": planner_debug.get("unknown_ratio"),  # alias
                    "status": planner_debug.get("status"),
                    "reason": planner_debug.get("reason"),
                    "arrival_timer_started": planner_debug.get("arrival_timer_started"),
                    "arrival_stop_timer": planner_debug.get("arrival_stop_timer"),
                    "arrival_stop_steps": planner_debug.get("arrival_stop_steps"),
                    "arrival_planar_velocity_l1_mps": planner_debug.get(
                        "arrival_planar_velocity_l1_mps"
                    ),
                    "arrival_success": planner_debug.get("arrival_success"),
                    "cost_mean": planner_debug.get("cost_mean"),
                    "blocked_ratio": planner_debug.get("blocked_ratio"),
                    # Semantic controller fields
                    "semantic_updated": planner_debug.get("semantic_updated"),
                    "semantic_age_steps": planner_debug.get("semantic_age_steps"),
                    "semantic_inference_ms": planner_debug.get("semantic_inference_ms"),
                    "semantic_projection_ms": planner_debug.get("semantic_projection_ms"),
                    "semantic_group_counts": planner_debug.get("semantic_group_counts"),
                    "semantic_update_count": planner_debug.get("semantic_update_count"),
                    "rgb_context_available": planner_debug.get("rgb_context_available"),
                    # Memory debug fields
                    "memory_enabled": planner_debug.get("memory_enabled"),
                    "visited_count": planner_debug.get("visited_count"),
                    "memory_cost_mean": planner_debug.get("memory_cost_mean"),
                    "memory_cost_max": planner_debug.get("memory_cost_max"),
                    # A* controller debug fields
                    "astar_status": planner_debug.get("astar_status"),
                    "astar_path_length_m": planner_debug.get("astar_path_length_m"),
                    "astar_path_num_cells": planner_debug.get("astar_path_num_cells"),
                    "astar_path_head_cells": planner_debug.get("astar_path_head_cells"),
                    "astar_first_heading_deg": planner_debug.get("astar_first_heading_deg"),
                    "astar_expanded_count": planner_debug.get("astar_expanded_count"),
                    "repair_profile_enabled": planner_debug.get("repair_profile_enabled"),
                    "repair_committed_path_active": planner_debug.get("repair_committed_path_active"),
                    "repair_committed_path_generation": planner_debug.get("repair_committed_path_generation"),
                    "repair_path_progress_index": planner_debug.get("repair_path_progress_index"),
                    "repair_robot_progress_index": planner_debug.get("repair_robot_progress_index"),
                    "repair_path_deviation_m": planner_debug.get("repair_path_deviation_m"),
                    "repair_last_replan_step": planner_debug.get("repair_last_replan_step"),
                    "repair_last_replan_status": planner_debug.get("repair_last_replan_status"),
                    "repair_replan_reason": planner_debug.get("repair_replan_reason"),
                    "repair_no_path_reuse_count": planner_debug.get("repair_no_path_reuse_count"),
                    "repair_no_motion_count": planner_debug.get("repair_no_motion_count"),
                    "repair_recovery_remaining": planner_debug.get("repair_recovery_remaining"),
                    "repair_recovery_count": planner_debug.get("repair_recovery_count"),
                    "repair_turn_in_place_threshold_deg": planner_debug.get("repair_turn_in_place_threshold_deg"),
                    "reference_waypoint_m": planner_debug.get("reference_waypoint_m"),
                    "reference_source": planner_debug.get("reference_source"),
                    "reference_mode": planner_debug.get("reference_mode"),
                    "reference_cone_deg": planner_debug.get("reference_cone_deg"),
                    "reference_angle_deg": planner_debug.get("reference_angle_deg"),
                    "reference_distance_m": planner_debug.get("reference_distance_m"),
                    "reference_path_index": planner_debug.get("reference_path_index"),
                    "reference_fallback_reason": planner_debug.get("reference_fallback_reason"),
                    "subgoal_candidate_count": planner_debug.get("subgoal_candidate_count"),
                    "subgoal_valid_candidate_count": planner_debug.get("subgoal_valid_candidate_count"),
                    "subgoal_selected_score": planner_debug.get("subgoal_selected_score"),
                    "subgoal_selected_goal_progress_m": planner_debug.get("subgoal_selected_goal_progress_m"),
                    "subgoal_selected_path_distance_m": planner_debug.get("subgoal_selected_path_distance_m"),
                    "subgoal_selected_cost_to_go_m": planner_debug.get("subgoal_selected_cost_to_go_m"),
                    "subgoal_selected_global_cost": planner_debug.get("subgoal_selected_global_cost"),
                    "subgoal_selected_unknown": planner_debug.get("subgoal_selected_unknown"),
                    "subgoal_selected_path_progress_m": planner_debug.get("subgoal_selected_path_progress_m"),
                    "subgoal_selected_reference_distance_m": planner_debug.get("subgoal_selected_reference_distance_m"),
                    "subgoal_min_goal_progress_m": planner_debug.get("subgoal_min_goal_progress_m"),
                    "subgoal_min_progress_ratio": planner_debug.get("subgoal_min_progress_ratio"),
                    "subgoal_goal_progress_gate_mode": planner_debug.get("subgoal_goal_progress_gate_mode"),
                    "subgoal_rejected_by_progress_count": planner_debug.get("subgoal_rejected_by_progress_count"),
                    "subgoal_valid_after_progress_count": planner_debug.get("subgoal_valid_after_progress_count"),
                    "subgoal_relax_reason": planner_debug.get("subgoal_relax_reason"),
                    "subgoal_endpoint_base_candidate_count": planner_debug.get("subgoal_endpoint_base_candidate_count"),
                    "subgoal_corridor_rejected_count": planner_debug.get("subgoal_corridor_rejected_count"),
                    "subgoal_fallback_corridor_rejected": planner_debug.get("subgoal_fallback_corridor_rejected"),
                    "subgoal_score_weights": planner_debug.get("subgoal_score_weights"),
                    "subgoal_config": planner_debug.get("subgoal_config"),
                    "top_k_candidates": planner_debug.get("top_k_candidates"),
                    # P15-1 A1 social dynamic cost provenance. These fields are
                    # debug/logging only; scoring is handled inside the controller.
                    "social_dynamic_risk_enabled": planner_debug.get("social_dynamic_risk_enabled"),
                    "social_dynamic_risk_source": planner_debug.get("social_dynamic_risk_source"),
                    "social_dynamic_risk_debug_only": planner_debug.get("social_dynamic_risk_debug_only"),
                    "uses_oracle_actor_pose_for_social_risk": planner_debug.get("uses_oracle_actor_pose_for_social_risk"),
                    "planner_social_risk_input_source": planner_debug.get("planner_social_risk_input_source"),
                    "social_dynamic_risk_max": planner_debug.get("social_dynamic_risk_max"),
                    "social_dynamic_risk_nonzero_cells": planner_debug.get("social_dynamic_risk_nonzero_cells"),
                    "social_dynamic_risk_tracks_count": planner_debug.get("social_dynamic_risk_tracks_count"),
                    "dynamic_social_cost_used": planner_debug.get("dynamic_social_cost_used"),
                    "social_cost_applied_to": planner_debug.get("social_cost_applied_to"),
                    "social_cost_weight": planner_debug.get("social_cost_weight"),
                    "social_cost_metric": planner_debug.get("social_cost_metric"),
                    "selected_ray_social_risk_mean": planner_debug.get("selected_ray_social_risk_mean"),
                    "selected_ray_social_risk_max": planner_debug.get("selected_ray_social_risk_max"),
                    "candidate_social_risk_min": planner_debug.get("candidate_social_risk_min"),
                    "candidate_social_risk_max": planner_debug.get("candidate_social_risk_max"),
                    "candidate_social_risk_mean": planner_debug.get("candidate_social_risk_mean"),
                    "candidate_social_risk_nonzero_count": planner_debug.get("candidate_social_risk_nonzero_count"),
                    "social_cost_selected_changed": planner_debug.get("social_cost_selected_changed"),
                    "social_cost_selected_score_delta": planner_debug.get("social_cost_selected_score_delta"),
                    "social_cost_baseline_selected_local_m": planner_debug.get("social_cost_baseline_selected_local_m"),
                    "social_cost_selected_local_m": planner_debug.get("social_cost_selected_local_m"),
                    "planner_behavior_modified_by_social_risk": planner_debug.get("planner_behavior_modified_by_social_risk"),
                    "height_risk_enabled": planner_debug.get("height_risk_enabled"),
                    "height_risk_weight": planner_debug.get("height_risk_weight"),
                    "height_risk_mode": planner_debug.get("height_risk_mode"),
                    "height_risk_elapsed_ms": planner_debug.get("height_risk_elapsed_ms"),
                    "selected_ray_height_risk_mean": planner_debug.get("selected_ray_height_risk_mean"),
                    "selected_ray_height_risk_max": planner_debug.get("selected_ray_height_risk_max"),
                    "candidate_ray_height_risk_mean_min": planner_debug.get("candidate_ray_height_risk_mean_min"),
                    "candidate_ray_height_risk_mean_max": planner_debug.get("candidate_ray_height_risk_mean_max"),
                    "candidate_ray_height_risk_mean_mean": planner_debug.get("candidate_ray_height_risk_mean_mean"),
                    "selected_ray_preferred_walkable_fraction": planner_debug.get("selected_ray_preferred_walkable_fraction"),
                    "selected_ray_normal_walkable_fraction": planner_debug.get("selected_ray_normal_walkable_fraction"),
                    "selected_ray_discouraged_fraction": planner_debug.get("selected_ray_discouraged_fraction"),
                    "selected_ray_blocked_semantic_fraction": planner_debug.get("selected_ray_blocked_semantic_fraction"),
                    "selected_ray_unknown_semantic_fraction": planner_debug.get("selected_ray_unknown_semantic_fraction"),
                    "selected_ray_earth_or_sand_fraction": planner_debug.get("selected_ray_earth_or_sand_fraction"),
                    "selected_ray_global_cell_count": planner_debug.get("selected_ray_global_cell_count"),
                    "selected_ray_global_blocked_fraction": planner_debug.get("selected_ray_global_blocked_fraction"),
                    "selected_ray_global_cost_blocked_fraction": planner_debug.get("selected_ray_global_cost_blocked_fraction"),
                    "selected_ray_global_unknown_fraction": planner_debug.get("selected_ray_global_unknown_fraction"),
                    "selected_ray_global_max_cost": planner_debug.get("selected_ray_global_max_cost"),
                    "selected_ray_global_mean_cost": planner_debug.get("selected_ray_global_mean_cost"),
                    # Edge density / F2c risk (P1-2b)
                    "selected_ray_edge_risk": planner_debug.get("selected_ray_edge_risk"),
                    "edge_risk_enabled": planner_debug.get("edge_risk_enabled"),
                    "edge_risk_weight": planner_debug.get("edge_risk_weight"),
                    "edge_risk_elapsed_ms": planner_debug.get("edge_risk_elapsed_ms"),
                    "selected_near_field_p90": planner_debug.get("selected_near_field_p90"),
                    "selected_near_field_max": planner_debug.get("selected_near_field_max"),
                    "candidate_near_field_p90_min": planner_debug.get("candidate_near_field_p90_min"),
                    "candidate_near_field_p90_max": planner_debug.get("candidate_near_field_p90_max"),
                    "candidate_near_field_p90_mean": planner_debug.get("candidate_near_field_p90_mean"),
                    "height_near_field_y_min_m": planner_debug.get("height_near_field_y_min_m"),
                    "height_near_field_y_max_m": planner_debug.get("height_near_field_y_max_m"),
                    "height_corridor_half_width_m": planner_debug.get("height_corridor_half_width_m"),
                    "height_risk_percentile": planner_debug.get("height_risk_percentile"),
                    "stuck_detector_count": planner_debug.get("stuck_detector_count"),
                    "stuck_detector_n3": planner_debug.get("stuck_detector_n3"),
                    "stuck_detector_n5": planner_debug.get("stuck_detector_n5"),
                    "stuck_detector_n8": planner_debug.get("stuck_detector_n8"),
                    "tiny_motion_with_forward": planner_debug.get("tiny_motion_with_forward"),
                    # P8-1: Enhanced stuck detection
                    "stuck_goal_no_progress": planner_debug.get("stuck_goal_no_progress"),
                    "stuck_low_displacement": planner_debug.get("stuck_low_displacement"),
                    "stuck_goal_window_size": planner_debug.get("stuck_goal_window_size"),
                    "stuck_goal_first_m": planner_debug.get("stuck_goal_first_m"),
                    "stuck_goal_last_m": planner_debug.get("stuck_goal_last_m"),
                    "stuck_disp_total_m": planner_debug.get("stuck_disp_total_m"),
                    # Recovery state machine (P1-3b)
                    "recovery_enabled": planner_debug.get("recovery_enabled"),
                    "recovery_active": planner_debug.get("recovery_active"),
                    "recovery_step_remaining": planner_debug.get("recovery_step_remaining"),
                    "recovery_attempt_count": planner_debug.get("recovery_attempt_count"),
                    "recovery_trigger_step": planner_debug.get("recovery_trigger_step"),
                    "recovery_turn_cmd": planner_debug.get("recovery_turn_cmd"),
                    "recovery_reason": planner_debug.get("recovery_reason"),
                    "recovery_cooldown_remaining": planner_debug.get("recovery_cooldown_remaining"),
                    "recovery_post_probe_remaining": planner_debug.get("recovery_post_probe_remaining"),
                    "recovery_waiting_for_stuck_clear": planner_debug.get("recovery_waiting_for_stuck_clear"),
                    "recovery_trigger_eligible": planner_debug.get("recovery_trigger_eligible"),
                    "recovery_block_reason": planner_debug.get("recovery_block_reason"),
                    "recovery_yaw_before": planner_debug.get("recovery_yaw_before"),
                    "recovery_bearing_before": planner_debug.get("recovery_bearing_before"),
                    "recovery_forced_replan": planner_debug.get("recovery_forced_replan"),
                    "global_observed_ratio": planner_debug.get("global_observed_ratio"),
                    "global_blocked_ratio": planner_debug.get("global_blocked_ratio"),
                    "cost_floor_count": planner_debug.get("cost_floor_count"),
                    "cost_floor_ratio": planner_debug.get("cost_floor_ratio"),
                    "earth_sand_count": planner_debug.get("earth_sand_count"),
                    "earth_sand_ratio": planner_debug.get("earth_sand_ratio"),
                    "semantic_blocked_cost_floor": planner_debug.get("semantic_blocked_cost_floor"),
                    "blocked_cost_floor": planner_debug.get("blocked_cost_floor"),
                    "robot_free_carve_radius_m": planner_debug.get("robot_free_carve_radius_m"),
                    "semantic_blocked_as_blocked": planner_debug.get("semantic_blocked_as_blocked"),
                    "protect_blocked_cells": planner_debug.get("protect_blocked_cells"),
                    "path_observed_fraction": planner_debug.get("path_observed_fraction"),
                    "path_unknown_fraction": planner_debug.get("path_unknown_fraction"),
                    "path_semantic_blocked_fraction": planner_debug.get("path_semantic_blocked_fraction"),
                    "path_cost_blocked_fraction": planner_debug.get("path_cost_blocked_fraction"),
                    "path_preferred_walkable_fraction": planner_debug.get("path_preferred_walkable_fraction"),
                    "path_discouraged_fraction": planner_debug.get("path_discouraged_fraction"),
                    "start_snapped": planner_debug.get("start_snapped"),
                    "start_snap_distance_m": planner_debug.get("start_snap_distance_m"),
                    # Footprint safety (P5-3)
                    "pre_safety_forward": planner_debug.get("pre_safety_forward"),
                    "safety_forward_scale": planner_debug.get("safety_forward_scale"),
                    "safety_hard_stop": planner_debug.get("safety_hard_stop"),
                    "safety_reason": planner_debug.get("safety_reason"),
                    "footprint_safety_enabled": planner_debug.get("footprint_safety_enabled"),
                    "footprint_height_risk_max": planner_debug.get("footprint_height_risk_max"),
                    "footprint_height_risk_mean": planner_debug.get("footprint_height_risk_mean"),
                    "footprint_height_risk_p90": planner_debug.get("footprint_height_risk_p90"),
                    "footprint_blocked_semantic_fraction": planner_debug.get("footprint_blocked_semantic_fraction"),
                    "footprint_earth_sand_fraction": planner_debug.get("footprint_earth_sand_fraction"),
                    "footprint_static_cost_max": planner_debug.get("footprint_static_cost_max"),
                    "footprint_static_cost_mean": planner_debug.get("footprint_static_cost_mean"),
                    "footprint_unknown_fraction": planner_debug.get("footprint_unknown_fraction"),
                    "footprint_sample_count": planner_debug.get("footprint_sample_count"),
                    # Debug fields (P5-3b)
                    "footprint_debug_total_samples": planner_debug.get("footprint_debug_total_samples"),
                    "footprint_debug_in_bounds_count": planner_debug.get("footprint_debug_in_bounds_count"),
                    "footprint_debug_in_bounds_ratio": planner_debug.get("footprint_debug_in_bounds_ratio"),
                    "footprint_debug_n_steps": planner_debug.get("footprint_debug_n_steps"),
                    "footprint_debug_n_lateral": planner_debug.get("footprint_debug_n_lateral"),
                    "footprint_debug_col_min": planner_debug.get("footprint_debug_col_min"),
                    "footprint_debug_col_max": planner_debug.get("footprint_debug_col_max"),
                    "footprint_debug_row_min": planner_debug.get("footprint_debug_row_min"),
                    "footprint_debug_row_max": planner_debug.get("footprint_debug_row_max"),
                    # New P5-3c fields
                    "footprint_height_risk_positive_count": planner_debug.get("footprint_height_risk_positive_count"),
                    "footprint_height_risk_positive_fraction": planner_debug.get("footprint_height_risk_positive_fraction"),
                    "footprint_height_risk_high_fraction_0p3": planner_debug.get("footprint_height_risk_high_fraction_0p3"),
                    "footprint_height_risk_high_fraction_0p7": planner_debug.get("footprint_height_risk_high_fraction_0p7"),
                    "footprint_height_risk_high_count_0p7": planner_debug.get("footprint_height_risk_high_count_0p7"),
                    "footprint_nearest_high_risk_distance_m": planner_debug.get("footprint_nearest_high_risk_distance_m"),
                    "footprint_safety_mode": planner_debug.get("footprint_safety_mode"),
                    "footprint_would_hard_stop": planner_debug.get("footprint_would_hard_stop"),
                    "footprint_would_forward_scale": planner_debug.get("footprint_would_forward_scale"),
                    # P8-3a: positive-forward no-motion contact feedback
                    "progress_contact_feedback_enabled": planner_debug.get("progress_contact_feedback_enabled"),
                    "progress_contact_active": planner_debug.get("progress_contact_active"),
                    "progress_contact_window_displacement_m": planner_debug.get("progress_contact_window_displacement_m"),
                    "progress_contact_window_goal_delta_m": planner_debug.get("progress_contact_window_goal_delta_m"),
                    "progress_contact_marked_cells": planner_debug.get("progress_contact_marked_cells"),
                    "progress_contact_force_replan": planner_debug.get("progress_contact_force_replan"),
                    "progress_contact_cooldown_remaining": planner_debug.get("progress_contact_cooldown_remaining"),
                    "progress_contact_window": planner_debug.get("progress_contact_window"),
                    "progress_contact_forward_threshold": planner_debug.get("progress_contact_forward_threshold"),
                    "progress_contact_displacement_threshold_m": planner_debug.get("progress_contact_displacement_threshold_m"),
                    "progress_contact_goal_progress_threshold_m": planner_debug.get("progress_contact_goal_progress_threshold_m"),
                    "positive_forward_no_motion": planner_debug.get("positive_forward_no_motion"),
                    "positive_forward_no_progress": planner_debug.get("positive_forward_no_progress"),
                    "tracking_failure_reason": planner_debug.get("tracking_failure_reason"),
                    # P11-0: hidden experimental contact-aware local objective gate
                    "contact_objective_gate_enabled": planner_debug.get("contact_objective_gate_enabled"),
                    "contact_objective_active": planner_debug.get("contact_objective_active"),
                    "contact_objective_triggered": planner_debug.get("contact_objective_triggered"),
                    "contact_objective_marked_cells": planner_debug.get("contact_objective_marked_cells"),
                    "contact_objective_protected_cells": planner_debug.get("contact_objective_protected_cells"),
                    "contact_objective_selected_ray_contact_fraction": planner_debug.get(
                        "contact_objective_selected_ray_contact_fraction"),
                    "contact_objective_selected_ray_contact_count": planner_debug.get(
                        "contact_objective_selected_ray_contact_count"),
                    "contact_objective_selected_ray_cell_count": planner_debug.get(
                        "contact_objective_selected_ray_cell_count"),
                    "contact_objective_candidate_rejected_count": planner_debug.get(
                        "contact_objective_candidate_rejected_count"),
                    "contact_objective_override_active": planner_debug.get("contact_objective_override_active"),
                    "contact_objective_override_reason": planner_debug.get("contact_objective_override_reason"),
                    "contact_objective_pre_override_forward": planner_debug.get(
                        "contact_objective_pre_override_forward"),
                    "contact_objective_pre_override_turn": planner_debug.get("contact_objective_pre_override_turn"),
                    "contact_objective_action_mode": planner_debug.get("contact_objective_action_mode"),
                    "contact_objective_turn_cmd": planner_debug.get("contact_objective_turn_cmd"),
                    "contact_objective_fraction_threshold": planner_debug.get(
                        "contact_objective_fraction_threshold"),
                    # P7-3: Trajectory rollout shield (lightweight per-step summary)
                    "traj_rollout_enabled": planner_debug.get("traj_rollout_enabled"),
                    "traj_rollout_mode": planner_debug.get("traj_rollout_mode"),
                    "traj_rollout_override_active": planner_debug.get("traj_rollout_override_active"),
                    "traj_rollout_override_reason": planner_debug.get("traj_rollout_override_reason"),
                    "traj_rollout_baseline_safe": planner_debug.get("traj_rollout_baseline_safe"),
                    "traj_rollout_baseline_hr_max": planner_debug.get("traj_rollout_baseline_hr_max"),
                    "traj_rollout_selected_primitive": planner_debug.get("traj_rollout_selected_primitive"),
                    "traj_rollout_selected_category": planner_debug.get("traj_rollout_selected_category"),
                    "traj_rollout_n_safe": planner_debug.get("traj_rollout_n_safe"),
                    "traj_rollout_n_safe_forward": planner_debug.get("traj_rollout_n_safe_forward"),
                    "traj_rollout_n_safe_turn_only": planner_debug.get("traj_rollout_n_safe_turn_only"),
                    "traj_rollout_n_safe_stop": planner_debug.get("traj_rollout_n_safe_stop"),
                }
        if synchronized_capture is not None:
            step_data["synchronized_multiview"] = {
                "source": synchronized_capture.get("capture_source"),
                "rgb_capture_profile": synchronized_capture.get("rgb_capture_profile"),
                "capture_start_timestamp": synchronized_capture.get("capture_start_timestamp"),
                "capture_end_timestamp": synchronized_capture.get("capture_end_timestamp"),
                "capture_timestamp": synchronized_capture.get("capture_timestamp"),
                "capture_duration_ms": synchronized_capture.get("capture_duration_ms"),
                "first_camera_id": synchronized_capture.get("first_camera_id"),
                "third_camera_id": synchronized_capture.get("third_camera_id"),
                "robot_pose": synchronized_capture.get("robot_pose"),
                "third_camera_pose": synchronized_capture.get("third_camera_pose"),
                "third_camera_horizontal_fov_deg": synchronized_capture.get(
                    "third_camera_horizontal_fov_deg"
                ),
                "local_topdown_camera_id": synchronized_capture.get(
                    "local_topdown_camera_id"
                ),
                "local_topdown_camera_pose": synchronized_capture.get(
                    "local_topdown_camera_pose"
                ),
                "local_topdown_camera_horizontal_fov_deg": synchronized_capture.get(
                    "local_topdown_camera_horizontal_fov_deg"
                ),
            }
        performance.mark("metric_and_presentation_preparation")
        if recorder is not None and should_save_depth:
            depth_raw = (
                synchronized_capture["depth_raw"]
                if synchronized_capture is not None
                else (capture["depth_raw"] if capture is not None
                      else depth_for_ctrl if depth_for_ctrl is not None else camera.capture_depth())
            )
            recorder.record_depth(
                step,
                depth_raw,
                step_data,
                robot_state={"pose": navigation_pose, "physical_pose": robot_pose},
                agent_states=agent_states,
                action=repr(action),
            )
            if synchronized_capture is not None and presentation_capture:
                recorder.record_multiview(step, synchronized_capture)
            grid = make_grid_2x2(capture, overlay) if capture is not None else None
        elif recorder is not None:
            recorder.record_step_metadata(
                step,
                step_data,
                robot_state={"pose": navigation_pose, "physical_pose": robot_pose},
                agent_states=agent_states,
                action=repr(action),
            )
        elif capture is not None:
            grid = make_grid_2x2(capture, overlay)
        if grid is not None:
            key = viewer.show(grid)
            if key == 27:
                return "quit"
            controller.handle_cv2_key(key)
        performance.finish_step()
        if task_terminal is not None:
            terminal = task_terminal(step_data)
            if terminal is not None:
                return terminal
        success = False if task_terminal is not None else (
            goal_success(navigation_pose, episode["goal"]) if success_gate is None else bool(success_gate(step_data)))
        if success:
            return "success"
        if policy_error is not None:
            raise policy_error
        if planner_error is not None:
            raise planner_error
        for checker in (contact_stopper, early_stop_checker):
            if checker is None:
                continue
            early_stop = checker(step_data)
            if early_stop:
                event = {
                    "event": "evaluation_early_stop",
                    "step": step,
                    **early_stop,
                }
                print_dynamic_event(event)
                if recorder is not None:
                    recorder.log_event(event)
                return str(early_stop.get("result", "stuck_timeout"))
        if done and not unreal_done_reported:
            unreal_done_reported = True
            event = {
                "step": step,
                "event": "unreal_done_ignored",
                "reason": "Track env done is not the custom PointGoal termination condition",
                "info_success": info.get("Success"),
            }
            print_dynamic_event(event)
            if recorder is not None:
                recorder.log_event(event)
    return "max_steps"


def print_dynamic_event(event):
    if event.get("event") != "dynamic_nav_goal":
        print(f"event {event.get('event')} step={event.get('step')} reason={event.get('reason', '')}")
        return
    if event.get("error"):
        print(f"dynamic {event.get('actor')} ERROR {event['error']}")
    else:
        print(
            f"dynamic {event.get('actor')} goal={event.get('goal')} "
            f"command={event.get('nav_command')} response={event.get('nav_response')}"
        )


def print_actor_spawn_summary(actors, episode):
    if not actors:
        return
    start = episode["start"]
    start_yaw = float(episode.get("start_yaw", 0.0))
    for actor in actors:
        loc = actor.get("spawn_location")
        if loc is None:
            continue
        distance_m = euclidean_distance(start, loc) / 100.0
        bearing = angle_diff_deg(yaw_to(start, loc), start_yaw)
        detail = (
            f"actor {actor.get('name')} kind={actor.get('kind')} "
            f"spawn={[round(float(v), 1) for v in loc[:3]]} "
            f"dist_from_start={distance_m:.1f}m bearing={bearing:+.0f}deg"
        )
        if actor.get("kind") == "car":
            route = actor.get("car_route") or {}
            goal = route.get("goal") or actor.get("nav_goal")
            detail += f" route={route.get('name')} goal={None if goal is None else [round(float(v), 1) for v in goal[:3]]}"
        print(detail)


def nearest_distance(robot_pose, agent_states, kind):
    distances = []
    for state in agent_states:
        if state["type"] != kind or state["pose"] is None or state.get("present") is False:
            continue
        distances.append(euclidean_distance(robot_pose[:3], state["pose"][:3]))
    return None if not distances else float(min(distances))


def robot_pose_from_step_info(sim, info):
    poses = info.get("Pose") if isinstance(info, dict) else None
    tracker_id = getattr(sim.base_env, "tracker_id", 0)
    if poses is not None and len(poses) > tracker_id:
        return poses[tracker_id]
    return sim.get_robot_pose()
