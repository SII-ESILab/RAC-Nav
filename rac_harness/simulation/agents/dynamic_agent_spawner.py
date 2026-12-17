import itertools
from copy import deepcopy
import json
import math
import random
import re
import time

import numpy as np

from rac_navbench.data.social_activity_protocol import (
    activity_state_at,
    planned_position_at,
    supervision_frame,
    validate_activity_actor,
)
from rac_navbench.data.social_activity_itinerary import MOVING, STATIONARY
from rac_navbench.data.pedestrian_lifecycle import (
    is_resident, resident_runtime_state, episode_speed_cm_s, pedestrian_motion_command,
)
from rac_navbench.data.social_motion import PreparedMotion
from rac_harness.simulation.envs.dynamic_clock import control_step_seconds
from rac_harness.simulation.utils.geometry import angle_diff_deg, offset_from_path_anchor, pose_forward_right, sample_polyline, yaw_to
from rac_harness.simulation.utils.geometry import euclidean_distance


MASK_COLORS = [
    [250, 40, 20],
    [40, 230, 90],
    [80, 60, 240],
    [245, 180, 35],
    [180, 50, 220],
    [30, 210, 235],
    [210, 90, 60],
    [120, 200, 40],
    [250, 120, 180],
    [110, 240, 210],
]


class DynamicAgentSpawner:
    def __init__(self, sim_env, config, rng=None, *, activity_station_policy="strict"):
        if activity_station_policy not in ("strict", "record"):
            raise ValueError("activity_station_policy must be 'strict' or 'record'")
        self.sim_env = sim_env
        self.config = config
        self.activity_station_policy = activity_station_policy
        self.activity_station_events = []
        self.rng = rng or random.Random(config.get("random_seed", 10))
        self.actors = []
        self._prepared_motions = {}
        self._color_cycle = itertools.cycle(MASK_COLORS)
        self._last_pose = {}
        self._initial_pose = {}
        self._car_routes = {}
        self._population_car_used = set()
        self._stuck_tracker = {}
        self._last_robot_pose = None
        self._last_robot_step = None
        self._robot_speed_cm_s = None
        self._activity_clock_actor = None
        self._activity_clock_origin_s = None
        self._activity_timestamp_s = None
        self._presentation_rig = None
        self._presentation_replay = None
        self._presentation_objects = []
        self._presentation_movement_modes = {}
        self._presentation_seated_frozen = set()

    @property
    def api(self):
        return self.sim_env.api

    @property
    def base_env(self):
        return self.sim_env.base_env

    def spawn_for_probe(self):
        probe_cfg = self.config.get("diagnostic_probe", {})
        player_pose = self.sim_env.get_robot_pose()
        player_loc = np.asarray(player_pose[:3], dtype=np.float32)
        forward, right, yaw = pose_forward_right(player_pose)
        forward_distance = float(probe_cfg.get("actor_forward_distance", 520.0))
        lateral_span = float(probe_cfg.get("actor_lateral_span", 520.0))
        specs = [
            ("human", -0.5 * lateral_span),
            ("car", 0.0),
            ("animal", 0.5 * lateral_span),
        ]
        actors = []
        for idx, (kind, lateral) in enumerate(specs):
            loc = player_loc + forward * forward_distance + right * lateral
            loc[2] = player_loc[2]
            name = f"probe_{kind}_{idx}"
            actor = self._spawn_one(kind, name, loc.tolist(), yaw + 90.0, idx)
            actors.append(actor)
        self.actors.extend(actors)
        return actors

    def spawn_path_conditioned(self, reference_path, difficulty="easy"):
        profile = self.config["difficulty_profiles"].get(difficulty, self.config["difficulty_profiles"]["easy"])
        counts = {
            "human": int(profile.get("humans", 0)),
            "car": int(profile.get("cars", 0)),
            "animal": int(profile.get("animals", 0)),
        }
        if not reference_path:
            return []
        corridor = self.config["interaction_corridor"]
        min_dist = float(corridor.get("min_distance_to_robot_spawn", 350.0))
        max_dist = float(corridor.get("max_distance_to_robot_spawn", 2500.0))
        width = float(corridor.get("corridor_width", 500.0))
        anchor_interval = float(corridor.get("path_anchor_interval", 300.0))
        spawn_path = sample_polyline(reference_path, anchor_interval)
        path_anchors = self._path_anchor_indices(spawn_path, min_dist, max_dist)
        actors = []
        actor_idx = 0
        kind_counts = {kind: 0 for kind in counts}
        for kind, count in counts.items():
            if not self.config["dynamic_agents"].get(kind, {}).get("enabled", False):
                continue
            for _ in range(count):
                kind_idx = kind_counts[kind]
                if kind == "car":
                    loc, yaw, route = self._car_spawn_pose(kind_idx)
                    if self.config["dynamic_agents"].get("car", {}).get("use_population_agent", False):
                        actor = self._use_population_car(name=f"{kind}_{actor_idx:03d}", loc=loc, yaw=yaw, route=route, idx=kind_idx)
                        actors.append(actor)
                        kind_counts[kind] += 1
                        actor_idx += 1
                        continue
                else:
                    loc, yaw = self._sample_path_spawn(kind, spawn_path, path_anchors, width, actors)
                    route = None
                name = f"{kind}_{actor_idx:03d}"
                actor = self._spawn_one(kind, name, loc, yaw, kind_idx)
                if route is not None:
                    actor["car_route"] = route
                actor["nav_mode"] = "spawned"
                actors.append(actor)
                kind_counts[kind] += 1
                actor_idx += 1
        self.actors.extend(actors)
        return actors

    def spawn_from_episode(self, episode_agents, *, episode=None):
        """Spawn exactly the dynamic actors described in an episode JSON."""
        actors = []
        kind_counts = {}
        if episode is not None:
            if self.actors or self._presentation_rig is not None:
                raise RuntimeError("episode presentation must be initialized only once")
            from rac_navbench.scripts.social_activity_conditions import ActivityConditions
            self._presentation_rig = ActivityConditions(self.api.client)
        for spec in episode_agents:
            kind = spec.get("type")
            if kind not in ("human", "animal", "car", "drone", "motorbike"):
                raise ValueError(f"Unsupported episode actor type: {kind!r}")
            if not self.config.get("dynamic_agents", {}).get(kind, {}).get("enabled", False):
                continue
            if kind not in ("human", "animal"):
                # First episode runner version keeps vehicles/aerial agents disabled.
                continue
            if spec.get("activity") is not None:
                validate_activity_actor(spec)
            local_idx = kind_counts.get(kind, 0)
            name = spec.get("id") or f"{kind}_{local_idx:03d}"
            itinerary = spec.get("activity", {}).get("protocol_version") == 2
            location, yaw = spec["spawn"], float(spec.get("yaw", 0.0))
            if itinerary:
                # Negative-time journeys have already progressed at navigation t=0.
                # Seek only during initialization; native movement is used thereafter.
                location = planned_position_at(spec, 0.0)
                yaw = self.itinerary_yaw_at(spec, 0.0)
            actor = self._spawn_one(kind, name, location, yaw, local_idx)
            skip_appearance = bool(
                self.config.get("dynamic_agents", {}).get(kind, {}).get("skip_appearance_assignment", False)
            )
            if spec.get("appearance_id") is not None and not skip_appearance:
                try:
                    if kind == "animal":
                        self.api.set_animal_appearance(name, int(spec["appearance_id"]))
                    elif kind == "human":
                        self.api.set_appearance(name, int(spec["appearance_id"]))
                    actor["appearance_id"] = int(spec["appearance_id"])
                except Exception as err:
                    if itinerary:
                        raise RuntimeError(f"{name}: itinerary appearance assignment failed") from err
                    actor["appearance_error"] = str(err)
            actor["episode_spec"] = dict(spec)
            if itinerary and self.config.get("dynamic_navigation", {}).get("prepared_motion_cache", True):
                self._prepared_motions[name] = PreparedMotion(spec["motion"])
            if is_resident(spec):
                p = np.asarray(spec['motion']['points_cm'], dtype=float)
                arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                actor['resident_progress_cm'] = float(np.interp(0., spec['motion']['time_s'], arc))
            if spec.get("activity") is not None:
                actor["activity"] = dict(spec["activity"])
                actor["runtime_activity_state"] = {
                    "present": False, "phase": "not_entered", "phase_index": None,
                    "animation_started_at_s": None,
                    "animation_runtime_claim": "single_montage_start_only",
                }
                if self._presentation_rig is None:
                    self._prepare_activity_props(actor)
                if itinerary:
                    self._activity_request(f'vreflect {name} set CharacterMovement.bRunPhysicsWithNoController true')
                    self._activity_request(f'vreflect {name} set CharacterMovement.MaxWalkSpeed {episode_speed_cm_s(spec)*1.4}')
                    if kind == "human":
                        self._configure_itinerary_floor_checks(actor)
                    self._set_activity_visibility(actor, is_resident(spec))
                    actor["initialization"] = "canonical_navigation_t0_not_measured_preroll"
            actor["density_role"] = spec.get("density_role")
            if spec.get("runtime_pressure") is not None:
                actor["runtime_pressure"] = dict(spec["runtime_pressure"])
            if spec.get("interaction_geometry") is not None:
                actor["interaction_geometry"] = dict(spec["interaction_geometry"])
            if spec.get("route"):
                actor["route"] = dict(spec["route"])
            if spec.get("behavior_event"):
                actor["behavior_event"] = dict(spec["behavior_event"])
                if spec.get("density_role") == "interaction":
                    actor["runtime_state"] = "WAIT_TRIGGER"
                    actor["runtime_state_transitions"] = [{"step": 0, "state": "WAIT_TRIGGER"}]
                    actor["runtime_evidence"] = {
                        "trigger_step": None,
                        "release_step": None,
                        "clear_step": None,
                        "minimum_interaction_distance_cm": None,
                        "last_measured_speed_cm_s": None,
                        "observed_speed_max_cm_s": 0.0,
                        "robot_anchor_step": None,
                        "actor_anchor_step": None,
                        "realized_anchor_gap_s": None,
                        "event_corridor_entered": False,
                        "interaction_acceptance_pass": None,
                        "minimum_following_distance_cm": None,
                        "time_in_following_range_s": 0.0,
                        "same_corridor": False,
                    }
            goal = spec.get("goal")
            actor["nav_goal"] = None if goal is None else [float(v) for v in goal[:3]]
            actor["goal_source"] = "episode_route" if itinerary else spec.get("goal_source", "episode")
            actor["behavior"] = spec.get("behavior", "episode_goal")
            actor["nav_mode"] = "episode_goal"
            actors.append(actor)
            kind_counts[kind] = local_idx + 1
        self.actors.extend(actors)
        if episode is not None:
            from rac_navbench.scripts.frozen_activity_replay import FrozenActivityReplay
            from rac_navbench.scripts.activity_task_objects import prepare_objects
            specs = [a["episode_spec"] for a in actors]
            names = [a["name"] for a in actors]
            for actor in actors:
                if any(p.get("seated") for p in actor.get("activity", {}).get("phases", [])):
                    self._presentation_movement_modes[actor["name"]] = json.loads(
                        self._presentation_rig.request(
                            f'vreflect {actor["name"]} get CharacterMovement.MovementMode'))["value"]
            self._presentation_replay = FrozenActivityReplay(
                self._presentation_rig, specs, names, source_sha256=None)
            presentation_episode = deepcopy(dict(episode, dynamic_agents=specs))
            self._presentation_objects = prepare_objects(
                self._presentation_rig, presentation_episode, names, self._presentation_replay)
            self._presentation_replay.restart_before_navigation()
            self._presentation_seated_frozen = {
                site["actor_id"] for site in presentation_episode.get("activity_object_sites", [])
                if site.get("seated_pose") and site["actor_id"] in names}
        return actors

    def cleanup_episode_presentation(self):
        if self._presentation_rig is not None:
            self._presentation_rig.cleanup()

    def _update_episode_presentation(self, now, planned, step):
        replay = getattr(self, "_presentation_replay", None)
        if replay is None:
            return None
        from rac_navbench.scripts.activity_task_objects import update_objects
        from rac_harness.simulation.envs.dynamic_clock import make_explicit_vbatch_request
        active = {a["name"]: state["present"] for a, _, state, _ in planned}
        commands, states = replay.prepare(now, [active.get(n, False) for n in replay.names])
        movement_changes = {}
        for name, state in zip(replay.names, states):
            frozen = name in self._presentation_seated_frozen
            if state["seated"] and not frozen:
                movement_changes[name] = True
            elif state["present"] and not state["seated"] and frozen:
                movement_changes[name] = False
            else:
                continue
            mode = "MOVE_None" if movement_changes[name] else self._presentation_movement_modes[name]
            commands.append(f'vreflect {name} set CharacterMovement.MovementMode {mode}')
        # Montage readback needs actual replies, not the motion clock's queued placeholders.
        batch = make_explicit_vbatch_request(self.api)
        replies = batch(commands, context="activity presentation", timeout=20) if commands else []
        result = replay.record(states, commands, replies, step=step, timestamp_s=now)
        if not result["passed"]:
            raise RuntimeError("activity presentation transition failed")
        for name, frozen in movement_changes.items():
            if frozen:
                self._presentation_seated_frozen.add(name)
            else:
                self._presentation_seated_frozen.remove(name)
        result["object_events"] = update_objects(
            self._presentation_rig, self._presentation_objects, states,
            [a["episode_spec"] for a in self.actors], now)
        return result if commands or result["object_events"] else None

    def start_episode_navigation(self):
        """Start movement using explicit per-actor goals from an episode JSON."""
        self._initial_pose = self._snapshot_pose_dict()
        events = []
        for actor in self.actors:
            goal = actor.get("nav_goal")
            event = {
                "event": "dynamic_nav_goal",
                "actor": actor["name"],
                "kind": actor["kind"],
                "goal": goal,
                "nav_command": None,
                "nav_response": None,
                "error": None,
                "source": "episode",
            }
            try:
                if actor["kind"] in ("human", "animal"):
                    if actor.get("goal_source") == "runtime_generate_nav_goal" or goal is None:
                        nav_cfg = self.config.get("dynamic_navigation", {})
                        goal_radius = nav_cfg.get("goal_radius", [600.0, 2200.0])
                        goal = self._generate_nav_goal(actor["name"], float(goal_radius[1]), float(goal_radius[0]))
                        actor["nav_goal"] = goal
                        event["goal"] = goal
                        event["source"] = "runtime_generate_nav_goal"
                    elif actor.get("goal_source") == "episode_route":
                        event["source"] = "episode_route"
                        if self._pedestrian_control_mode() == "scripted":
                            if (actor.get("route") or {}).get("motion_mode") == "timed_activity_replay":
                                if self._activity_clock_actor is None:
                                    self._activity_clock_actor = actor["name"]
                                    self._activity_time_s(refresh=True)
                                actor["nav_goal"] = None
                                actor["nav_mode"] = "timed_activity_replay"
                                self._stop_scripted_pedestrian(actor)
                                event["nav_command"] = "timed_activity_replay"
                                event["nav_response"] = {
                                    "primary": True,
                                    "mode": "timed_activity_replay",
                                    "clock": "UE_GetGameTimeSinceCreation_relative_to_replay_start",
                                }
                                events.append(event)
                                continue
                            if self._has_robot_progress_trigger(actor):
                                # Waiting actors must not retain the episode
                                # goal, otherwise the legacy route branch sees
                                # them as already reached before the trigger.
                                actor["nav_goal"] = None
                                actor["nav_mode"] = "waiting_trigger"
                                event["nav_command"] = "wait_for_robot_trigger"
                                event["nav_response"] = {
                                    "primary": True,
                                    "mode": "waiting_trigger",
                                    "trigger": actor.get("behavior_event", {}).get("trigger"),
                                }
                            else:
                                event["nav_command"] = "scripted_route"
                                event["nav_response"] = self._start_scripted_pedestrian(actor)
                            events.append(event)
                            continue
                    command = "nav_to_goal_bypath"
                    event["nav_command"] = command
                    event["nav_response"] = self._send_nav_command(actor["name"], goal, command)
                    actor["nav_mode"] = "episode_navmesh"
                else:
                    event["nav_command"] = "disabled"
                    event["nav_response"] = {"primary": "disabled_in_episode_runner_v1"}
                    actor["nav_mode"] = "disabled"
            except Exception as err:
                actor["nav_mode"] = "nav_error"
                actor["last_nav_error"] = str(err)
                event["error"] = str(err)
            events.append(event)
        self._car_routes = self._build_car_routes()
        return events

    def _use_population_car(self, name, loc, yaw, route, idx):
        cars = self.sim_env.population_agents_by_type("car")
        used_names = set(self._population_car_used)
        available = [(slot, car_name) for slot, car_name in cars if car_name not in used_names]
        if not available:
            raise RuntimeError("No official population car agent is available; build env with agent_categories ['player', 'car'].")
        slot, car_name = available[idx % len(available)]
        self._population_car_used.add(car_name)
        color = next(self._color_cycle)
        car_cfg = self.config["dynamic_agents"].get("car", {})
        scale = self._scale("car", self.base_env.agents.get(car_name, self._template("car")))
        loc = [float(v) for v in loc[:3]]
        try:
            self.api.set_obj_scale(car_name, scale)
            self.api.set_obj_color(car_name, color)
            self.api.set_random(car_name, 0)
            self.api.set_interval(car_name, self.base_env.interval)
            self.api.set_obj_location(car_name, loc)
            self.api.set_obj_rotation(car_name, [0.0, float(yaw), 0.0])
            self.api.set_phy(car_name, int(car_cfg.get("population_agent_physics", 1)))
        except Exception as err:
            raise RuntimeError(f"Failed to configure official population car {car_name}: {err}") from err
        return {
            "name": car_name,
            "alias": name,
            "kind": "car",
            "color_rgb": color,
            "spawn_location": loc,
            "spawn_yaw": float(yaw),
            "scale": scale,
            "asset_path": "official_population_agent",
            "population_agent": True,
            "population_slot": int(slot),
            "car_route": route,
            "nav_mode": "population_agent",
        }

    def start_navigation(self):
        """Start validated dynamic-obstacle movement for spawned actors."""
        self._initial_pose = self._snapshot_pose_dict()
        events = []
        nav_cfg = self.config.get("dynamic_navigation", {})
        goal_radius = nav_cfg.get("goal_radius", [600.0, 2200.0])
        radius_min = float(goal_radius[0])
        radius_max = float(goal_radius[1])
        for actor in self.actors:
            event = self._assign_nav_goal(actor, radius_max, radius_min)
            events.append(event)
        self._car_routes = self._build_car_routes()
        return events

    def update_navigation(self, step, states=None, states_fresh=True):
        """Update dynamic actors and return event rows for recorder logs."""
        if states is None:
            states = self.snapshot_states()
        events = []
        nav_cfg = self.config.get("dynamic_navigation", {})
        replan_every = int(nav_cfg.get("human_animal_replan_every", 0))
        goal_tolerance = float(nav_cfg.get("human_animal_goal_tolerance", 160.0))
        goal_radius = nav_cfg.get("goal_radius", [600.0, 2200.0])
        radius_min = float(goal_radius[0])
        radius_max = float(goal_radius[1])
        by_name = {state["id"]: state for state in states}
        self._update_runtime_evidence(step, states)
        events.extend(self._update_timed_activity_replays(step, by_name))
        events.extend(self._activate_waiting_scripted_pedestrians(step))
        events.extend(self._update_scripted_pedestrians(step, by_name, states_fresh))
        if states_fresh:
            for actor in self.actors:
                if actor.get("_despawned"):
                    continue
                if actor["kind"] not in ("human", "animal"):
                    continue
                if actor.get("nav_mode") in {"scripted_route", "timed_activity_replay"}:
                    continue
                if actor.get("nav_mode") in {"waiting_trigger", "holding", "scripted_route_complete"}:
                    continue
                state = by_name.get(actor["name"], {})
                goal_distance = state.get("goal_distance")
                periodic_replan = replan_every > 0 and step > 0 and step % replan_every == 0
                if actor.get("goal_source") == "episode_route":
                    route_tolerance = float(nav_cfg.get("pedestrian_route_goal_tolerance", min(goal_tolerance, 70.0)))
                    reached_goal = goal_distance is not None and float(goal_distance) <= route_tolerance
                    stuck_event = self._detect_route_stuck(actor, state, step, route_tolerance)
                    if stuck_event is not None:
                        events.append(stuck_event)
                    if reached_goal:
                        events.append(self._advance_route_goal(actor, step, reason="reached_goal"))
                    elif stuck_event is not None:
                        events.append(self._advance_route_goal(actor, step, reason="stuck_recover"))
                else:
                    reached_goal = goal_distance is not None and float(goal_distance) <= goal_tolerance
                    if not (reached_goal or periodic_replan):
                        continue
                    if actor.get("last_nav_step") != step:
                        events.append({"step": step, **self._assign_nav_goal(actor, radius_max, radius_min)})
                        actor["last_nav_step"] = step
        events.extend(self._update_scripted_cars_if_needed(step, states))
        return events

    def _pedestrian_control_mode(self):
        return str(self.config.get("dynamic_navigation", {}).get("pedestrian_control_mode", "navmesh")).lower()

    def _activity_time_s(self, step=None, *, refresh=False):
        """Return one cached relative UE simulation time for the current update."""
        if refresh or self._activity_timestamp_s is None:
            runtime_clock = getattr(self, '_runtime_clock', None)
            cached_elapsed = (
                runtime_clock.cached_elapsed()
                if runtime_clock is not None and hasattr(runtime_clock, 'cached_elapsed')
                else None
            )
            if (cached_elapsed is None and runtime_clock is not None
                    and getattr(runtime_clock, 'origin', None) is not None
                    and callable(getattr(runtime_clock, 'now', None))):
                # The action clock can be bound to world time rather than the
                # creation time of this pawn. Always use its source and origin
                # together, including initialization before the first readback.
                cached_elapsed = runtime_clock.now() - runtime_clock.origin
            if cached_elapsed is not None:
                elapsed = float(cached_elapsed)
                if not math.isfinite(elapsed):
                    raise RuntimeError("UE activity clock returned a non-finite value")
            else:
                if self._activity_clock_actor is None:
                    timed = [actor for actor in self.actors
                             if (actor.get("route") or {}).get("motion_mode") == "timed_activity_replay"]
                    if not timed:
                        return 0.0
                    self._activity_clock_actor = timed[0]["name"]
                reply = self._activity_call(self._activity_clock_actor, "GetGameTimeSinceCreation")
                now = float(reply["ReturnValue"])
                if not math.isfinite(now):
                    raise RuntimeError("UE activity clock returned a non-finite value")
                if self._activity_clock_origin_s is None:
                    self._activity_clock_origin_s = now
                elapsed = now - self._activity_clock_origin_s
            history_start = float(getattr(self, '_activity_history_start_s', 0.))
            if elapsed < history_start-1e-6:
                raise RuntimeError("UE activity clock moved backwards")
            if (getattr(self, '_activity_history_start_s', None) is not None
                    and self._activity_timestamp_s is not None
                    and elapsed < self._activity_timestamp_s-1e-4):
                raise RuntimeError('UE activity world clock moved backwards during history')
            self._activity_timestamp_s = max(history_start, elapsed)
        return float(self._activity_timestamp_s)

    def _configure_itinerary_floor_checks(self, actor):
        # Rounded floor sweeps can report the upper lip as the lower floor,
        # preventing native StepUp at overlapping floor/boardwalk seams.
        # Use UE's flat-base floor query; capsule collision and step limits stay intact.
        field = "CharacterMovement.bUseFlatBaseForFloorChecks"
        self._activity_request(f"vreflect {actor['name']} set {field} true")
        reply = json.loads(self._activity_request(f"vreflect {actor['name']} get {field}"))
        if reply.get("value") is not True:
            raise RuntimeError(f"{actor['name']}: flat-base floor checks were not applied: {reply}")
        actor["floor_checks"] = "flat_base"

    def _activity_request(self, command):
        buffer = getattr(self, "_activity_command_buffer", None)
        if buffer is not None:
            buffer.append(command)
            return json.dumps({"ReturnValue": True})
        client = getattr(self.api, "client", None)
        if client is None:
            raise RuntimeError("timed activity replay needs the UnrealCV client")
        reply = client.request(command, timeout=20)
        if reply is None or str(reply).lower().startswith("error"):
            raise RuntimeError(f"{command}: {reply}")
        return reply

    def _flush_activity_commands(self, commands):
        if not commands:
            return []
        runtime_clock = getattr(self, '_runtime_clock', None)
        defer = getattr(runtime_clock, 'defer_pre_motion_commands', None)
        if defer is not None:
            replies = defer(commands)
        else:
            replies = None
        client = getattr(self.api, "client", None)
        if client is None:
            raise RuntimeError("timed activity replay needs the UnrealCV client")
        if (replies is None
                and getattr(self.api, 'use_explicit_vbatch', False)
                and hasattr(self.api, 'request_explicit_vbatch')):
            replies = self.api.request_explicit_vbatch(
                commands, context='timed activity controls', timeout=20)
        elif replies is None:
            replies = client.request(commands, timeout=20)
        if not isinstance(replies, (list, tuple)) or len(replies) != len(commands):
            raise RuntimeError("timed activity batch returned an incomplete response")
        for command, reply in zip(commands, replies):
            if reply is None or str(reply).lower().startswith("error"):
                raise RuntimeError(f"{command}: {reply}")
            if command.startswith("vreflect ") and " CALL_JSON " in command:
                value = json.loads(reply)
                if value.get("ReturnValue") is False:
                    raise RuntimeError(f"{command}: returned false")
        return replies

    def _activity_call(self, name, function, **arguments):
        reply = self._activity_request(
            f"vreflect {name} CALL_JSON {function} "
            + json.dumps(arguments, separators=(",", ":"))
        )
        value = json.loads(reply)
        if value.get("ReturnValue") is False:
            raise RuntimeError(f"{name}.{function} returned false")
        return value

    def _prepare_activity_props(self, actor):
        actor["_activity_props"] = {}
        phases = (actor.get("activity") or {}).get("phases") or []
        for phase_index, phase in enumerate(phases):
            names = []
            for prop_index, prop in enumerate(phase.get("props") or []):
                name = f"{actor['name']}_activity_prop_{phase_index}_{prop_index}"
                reply = self._activity_request(
                    f"vset /objects/spawn_from_path_wo_annotation {prop['asset']} {name} 0 0 -1000"
                )
                if str(reply).strip() != name:
                    raise RuntimeError(f"unexpected spawned activity prop: {reply}")
                self._activity_call(name, "SetActorEnableCollision", bNewActorEnableCollision=False)
                mesh = json.loads(self._activity_request(f"vreflect {actor['name']} get Mesh"))["value"]["path"]
                self._activity_call(
                    name, "K2_AttachToComponent", Parent=mesh, SocketName=prop["socket"],
                    LocationRule="SnapToTarget", RotationRule="SnapToTarget",
                    ScaleRule="KeepWorld", bWeldSimulatedBodies=False,
                )
                location = dict(zip(("X", "Y", "Z"), prop["location"]))
                rotation = dict(zip(("Pitch", "Yaw", "Roll"), prop["rotation"]))
                scale = prop.get("scale", 1.0)
                values = scale if isinstance(scale, (list, tuple)) else [scale] * 3
                self._activity_call(name, "K2_SetActorRelativeLocation", NewRelativeLocation=location,
                                    bSweep=False, bTeleport=True)
                self._activity_call(name, "K2_SetActorRelativeRotation", NewRelativeRotation=rotation,
                                    bSweep=False, bTeleport=True)
                self._activity_call(name, "SetActorScale3D",
                                    NewScale3D=dict(zip(("X", "Y", "Z"), values)))
                self._activity_call(name, "SetActorHiddenInGame", bNewHidden=True)
                names.append(name)
            actor["_activity_props"][phase_index] = names

    def _set_activity_prop_visibility(self, actor, phase_index):
        for index, names in actor.get("_activity_props", {}).items():
            visible = phase_index is not None and int(index) == int(phase_index)
            for name in names:
                self._activity_call(name, "SetActorHiddenInGame", bNewHidden=not visible)

    @staticmethod
    def itinerary_yaw_at(spec, timestamp_s, *, prepared=None):
        motion = spec['motion']
        if prepared is not None and prepared.yaw is not None:
            prepared.require_source(motion)
            return math.degrees(float(np.interp(timestamp_s, prepared.times, prepared.yaw)))
        times = np.asarray(motion['time_s'], dtype=float)
        if 'yaw_deg' in motion:
            yaw = np.unwrap(np.radians(np.asarray(motion['yaw_deg'], dtype=float)))
        else:
            # Older frozen episodes contain only sampled positions.  Preserve
            # those inputs and derive the route heading for the few runtime
            # operations that need an initial/facing yaw.  Repeated points
            # (activity waits) inherit the nearest non-zero route heading.
            points = np.asarray(motion['points_cm'], dtype=float)
            if len(points) < 2 or len(times) != len(points):
                raise ValueError(f"{spec.get('id', '<actor>')}: motion cannot derive yaw")
            delta = np.diff(points[:, :2], axis=0)
            distance = np.linalg.norm(delta, axis=1)
            moving = distance > 1e-6
            if not moving.any():
                yaw = np.zeros(len(points), dtype=float)
            else:
                segment_yaw = np.empty(len(delta), dtype=float)
                segment_yaw[moving] = np.arctan2(delta[moving, 1], delta[moving, 0])
                valid_indices = np.flatnonzero(moving)
                for index in np.flatnonzero(~moving):
                    nearest = valid_indices[np.argmin(np.abs(valid_indices - index))]
                    segment_yaw[index] = segment_yaw[nearest]
                yaw = np.r_[segment_yaw[0],
                            (segment_yaw[:-1] + segment_yaw[1:]) / 2.0,
                            segment_yaw[-1]]
                yaw = np.unwrap(yaw)
        return math.degrees(float(np.interp(timestamp_s, times, yaw)))

    def _set_activity_visibility(self, actor, visible):
        if is_resident(actor.get("episode_spec") or {}) and not visible:
            raise RuntimeError("resident pedestrian cannot be hidden before episode cleanup")
        if actor.get("_activity_visible") is bool(visible):
            return
        if (actor.get('episode_spec') or {}).get('activity', {}).get('protocol_version') == 2:
            # These scripted characters are unpossessed. Hidden future arrivals
            # have collision disabled. Stop gravity as well: the UE character
            # can otherwise fall far below the map before its entry time.
            if not visible:
                self._activity_request(
                    f"vreflect {actor['name']} set CharacterMovement.GravityScale 0")
            self._activity_request(
                f"vreflect {actor['name']} set CharacterMovement.bRunPhysicsWithNoController "
                + str(bool(visible)).lower())
            if not visible:
                self._activity_request(
                    f"vreflect {actor['name']} set CharacterMovement.Velocity (X=0,Y=0,Z=0)")
        payload = json.dumps({"bNewHidden": not bool(visible)}, separators=(",", ":"))
        self._activity_request(f"vreflect {actor['name']} CALL_JSON SetActorHiddenInGame {payload}")
        payload = json.dumps({"bNewActorEnableCollision": bool(visible)}, separators=(",", ":"))
        self._activity_request(f"vreflect {actor['name']} CALL_JSON SetActorEnableCollision {payload}")
        if visible and (actor.get('episode_spec') or {}).get('activity', {}).get('protocol_version') == 2:
            self._activity_request(
                f"vreflect {actor['name']} set CharacterMovement.GravityScale 1")
        actor["_activity_visible"] = bool(visible)

    def _set_activity_phase(self, actor, state, timestamp_s, step):
        previous = actor.get("runtime_activity_state") or {}
        key = (state.get("phase"), state.get("phase_index"))
        if key == (previous.get("phase"), previous.get("phase_index")):
            return None
        if getattr(self, "_presentation_replay", None) is None and previous.get("animation"):
            self._activity_request(f"vbp {actor['name']} stop_social_anim_montage")
        if getattr(self, "_presentation_replay", None) is None:
            self._set_activity_prop_visibility(actor, state.get("phase_index"))
        animation = state.get("animation")
        if animation and getattr(self, "_presentation_replay", None) is None:
            # The command starts one reviewed montage. It is not treated as a
            # loop or as proof that animation lasts for the complete phase.
            self._activity_request(f"vbp {actor['name']} set_social_anim {animation}")
        claim = "frozen_activity_presentation" if getattr(self, "_presentation_replay", None) is not None else "single_montage_start_only"
        actor["runtime_activity_state"] = {
            **state,
            "animation_started_at_s": float(timestamp_s) if animation else None,
            "animation_runtime_claim": claim,
        }
        return {
            "step": int(step), "event": "timed_activity_phase",
            "actor": actor["name"], "timestamp_s": float(timestamp_s),
            "phase": state["phase"], "phase_index": state.get("phase_index"),
            "animation": animation, "animation_runtime_claim": claim,
        }

    def _command_activity_motion(self, actor, now, step, *, speed, yaw=None, target=None):
        """Keep the exact queued controls with the target used to construct them."""
        commands = []
        if yaw is not None:
            commands.append(f"vset /object/{actor['name']}/rotation 0 {float(yaw):.9f} 0")
        commands.append(f"vbp {actor['name']} set_move 0 {speed}")
        actor["last_motion_command"] = {
            "step": int(step), "time_s": float(now),
            "target_xyz_cm": None if target is None else [float(v) for v in target[:3]],
            "yaw_deg": None if yaw is None else float(yaw), "speed_cm_s": float(speed),
            "commands": commands,
            "submission": "queued_for_batch_validation",
        }
        for command in commands:
            self._activity_request(command)

    def _update_timed_activity_replays(self, step, by_name, *, motion_actor_names=None):
        events = []
        selected_motion_actors = (
            None if motion_actor_names is None else set(motion_actor_names)
        )
        now = self._activity_time_s(step, refresh=True)
        dt = control_step_seconds(self.config)
        timed_actors = [actor for actor in self.actors
                        if actor.get("nav_mode") == "timed_activity_replay"]
        planned = []
        # Collection rejects missed stations; evaluation can record interference
        # while continuing the same frozen activity commands and timeline.
        for actor in timed_actors:
            spec = actor["episode_spec"]
            state = activity_state_at(spec, now)
            current = (by_name.get(actor["name"]) or {}).get("pose")
            state = resident_runtime_state(spec, state, current)
            runtime = actor.get("runtime_activity_state") or {}
            entering_activity = (
                state["present"] and (
                    state["phase"] in STATIONARY
                    if spec.get("activity", {}).get("protocol_version") == 2
                    else state["phase"] != "passage")
                and (state.get("phase"), state.get("phase_index"))
                != (runtime.get("phase"), runtime.get("phase_index"))
            )
            if entering_activity:
                if current is None:
                    raise RuntimeError(f"{actor['name']} has no pose at activity phase entry")
                expected = np.asarray(planned_position_at(spec, now, prepared=getattr(self, "_prepared_motions", {}).get(actor["name"])), dtype=float)
                error_cm = float(np.linalg.norm(np.asarray(current[:3], dtype=float) - expected[:3]))
                tolerance = float(self.config.get("dynamic_navigation", {}).get(
                    "activity_station_tolerance_cm", 60.0
                ))
                if error_cm > tolerance:
                    if self.activity_station_policy == "strict":
                        raise RuntimeError(
                            f"{actor['name']} activity station error {error_cm:.1f}cm exceeds {tolerance:.1f}cm; "
                            f"step={step} activity_time_s={now:.3f} phase={state['phase']} "
                            f"actual_xyz_cm={list(current[:3])} expected_xyz_cm={expected[:3].tolist()} "
                            f"spawn_xyz_cm={actor.get('spawn_location')}"
                        )
                    runtime_clock = getattr(self, "_runtime_clock", None)
                    world_origin = getattr(runtime_clock, "origin", None)
                    station_event = {
                        "event": "timed_activity_station_deviation",
                        "policy": self.activity_station_policy,
                        "actor": actor["name"], "step": int(step),
                        "timestamp_s": float(now), "activity_time_s": float(now),
                        "world_time_s": (
                            None if world_origin is None else float(world_origin) + float(now)
                        ),
                        "phase": state["phase"], "phase_index": state.get("phase_index"),
                        "actual_xyz_cm": [float(v) for v in current[:3]],
                        "expected_xyz_cm": expected[:3].tolist(),
                        "error_cm": error_cm, "tolerance_cm": tolerance,
                    }
                    self.activity_station_events.append(station_event)
                    events.append(station_event)
            planned.append((actor, spec, state, current))

        presentation = self._update_episode_presentation(now, planned, step)
        if presentation is not None:
            events.append(dict(event="activity_presentation", **presentation))
        commands = []
        self._activity_command_buffer = commands
        try:
            for actor, spec, state, current in planned:
                was_visible = actor.get("_activity_visible")
                self._set_activity_visibility(actor, state["present"])
                event = self._set_activity_phase(actor, state, now, step)
                if event is not None:
                    events.append(event)
                issue_motion_command = (
                    selected_motion_actors is None
                    or actor["name"] in selected_motion_actors
                    or event is not None
                    or was_visible != state["present"]
                )
                if not issue_motion_command:
                    continue
                moving = (state["phase"] in MOVING if spec.get("activity", {}).get("protocol_version") == 2
                          else state["phase"] == "passage")
                moving = moving or (is_resident(spec) and state["phase"] == "departure_pending")
                if not state["present"] and was_visible is False:
                    continue
                if not state["present"] or not moving:
                    yaw = state.get("activity_yaw_deg")
                    if state['present'] and spec.get('activity', {}).get('protocol_version') == 2:
                        yaw = self.itinerary_yaw_at(spec, now, prepared=getattr(self, "_prepared_motions", {}).get(actor["name"]))
                    self._command_activity_motion(
                        actor, now, step, speed=0,
                        yaw=yaw if state["present"] else None,
                    )
                    continue
                if current is None:
                    self._command_activity_motion(actor, now, step, speed=0)
                    continue
                command = pedestrian_motion_command(
                    spec, state, current, now, dt, actor.get("resident_progress_cm"),
                    prepared=getattr(self, "_prepared_motions", {}).get(actor["name"]))
                if is_resident(spec):
                    actor["resident_progress_cm"] = command['progress_cm']
                self._command_activity_motion(
                    actor, now, step, speed=command['speed_cm_s'],
                    yaw=command['yaw_deg'], target=command['target_cm'],
                )
        finally:
            self._activity_command_buffer = None
        self._flush_activity_commands(commands)
        return events

    def dynamic_supervision_frame(self, step, states, *, split, base_episode_id,
                                  episode_id, benchmark_level, source_run_id):
        specs = [actor["episode_spec"] for actor in self.actors
                 if (actor.get("route") or {}).get("motion_mode") == "timed_activity_replay"]
        return supervision_frame(
            timestamp_s=self._activity_time_s(step), step=step, split=split,
            base_episode_id=base_episode_id, episode_id=episode_id,
            benchmark_level=benchmark_level, source_run_id=source_run_id, actors=specs,
            actual_states=self.annotate_activity_states(step, states),
        )

    def annotate_activity_states(self, step, states):
        """Add lifecycle evidence for logging after controller context is built."""
        now = self._activity_time_s(step)
        actors = {actor["name"]: actor for actor in self.actors
                  if (actor.get("route") or {}).get("motion_mode") == "timed_activity_replay"}
        result = []
        for state in states:
            row = dict(state)
            actor = actors.get(str(state.get("id")))
            if actor is not None:
                authored = activity_state_at(actor["episode_spec"], now)
                runtime = actor.get("runtime_activity_state") or {}
                phase_matches = runtime.get("phase") == authored["phase"]
                if is_resident(actor['episode_spec']) and authored['phase'] in {'departure_pending', 'resident_wait'}:
                    phase_matches = runtime.get('phase') in {'departure_pending', 'resident_wait'}
                row.update(
                    present=bool(authored["present"]),
                    activity_phase=runtime.get("phase"),
                    authored_activity_phase=authored["phase"],
                    activity_command_acknowledged=(
                        phase_matches
                        and actor.get("last_activity_error") is None
                    ),
                )
                if is_resident(actor['episode_spec']):
                    row.update(lifecycle_policy=actor['episode_spec']['lifecycle']['policy'],
                               cleanup_allowed=False,
                               actual_arrival_error_cm=runtime.get('actual_arrival_error_cm'))
            result.append(row)
        return result

    def _has_robot_progress_trigger(self, actor):
        event = actor.get("behavior_event") or {}
        trigger = event.get("trigger") or {}
        return str(trigger.get("type", "")).lower() == "robot_progress" and event.get("anchor_xyz_cm") is not None

    def _set_runtime_state(self, actor, state, step):
        if actor.get("density_role") != "interaction":
            return
        actor["runtime_state"] = state
        actor.setdefault("runtime_state_transitions", []).append({"step": int(step), "state": state})

    def _runtime_evidence_payload(self, actor, step=None):
        evidence = dict(actor.get("runtime_evidence") or {})
        event = actor.get("behavior_event") or {}
        runtime = actor.get("runtime_pressure") or (actor.get("episode_spec") or {}).get("runtime_pressure") or {}
        evidence.update(
            {
                "behavior_id": event.get("behavior_id"),
                "actor_id": actor.get("name"),
                "state": actor.get("runtime_state"),
                "state_transitions": list(actor.get("runtime_state_transitions") or []),
                "configured_speed_cm_s": runtime.get("speed_cm_s", (actor.get("episode_spec") or {}).get("speed_cm_s")),
                "configured_start_delay_s": runtime.get("start_delay_s", (actor.get("episode_spec") or {}).get("start_delay_s", 0.0)),
                "configured_hold_duration_s": runtime.get("hold_duration_s", (actor.get("episode_spec") or {}).get("hold_duration_s")),
                "route_angle_to_robot_tangent_deg": ((actor.get("interaction_geometry") or {}).get("route_angle_to_robot_tangent_deg")),
            }
        )
        pressure = event.get("pressure") or {}
        if pressure.get("primary_delta_type") == "crossing_gap_s":
            evidence["configured_crossing_gap_s"] = float(pressure.get("value"))
        if step is not None:
            evidence["last_step"] = int(step)
        return evidence

    @staticmethod
    def _distance_to_anchor(pose, anchor):
        if pose is None or anchor is None or len(pose) < 2 or len(anchor) < 2:
            return None
        return float(math.hypot(float(pose[0]) - float(anchor[0]), float(pose[1]) - float(anchor[1])))

    @staticmethod
    def _route_distance_to_anchor(actor, anchor):
        """Return route distance from the actor spawn to its event anchor."""
        points = ((actor.get("route") or {}).get("points") or [])
        if len(points) < 2 or anchor is None:
            return None
        best_index = min(
            range(len(points)),
            key=lambda index: math.hypot(float(points[index][0]) - float(anchor[0]), float(points[index][1]) - float(anchor[1])),
        )
        return sum(
            math.hypot(float(points[index + 1][0]) - float(points[index][0]), float(points[index + 1][1]) - float(points[index][1]))
            for index in range(best_index)
        )

    def _b6_eta_sync_ready(self, actor, robot_xyz, step):
        """Activate B6 when robot and pedestrian ETAs realize the configured gap."""
        event = actor.get("behavior_event") or {}
        pressure = event.get("pressure") or {}
        anchor = event.get("anchor_xyz_cm")
        runtime = actor.get("runtime_pressure") or {}
        robot_distance = self._distance_to_anchor(robot_xyz, anchor)
        robot_speed = float(self._robot_speed_cm_s or 0.0)
        actor_speed = float(runtime.get("speed_cm_s") or 0.0)
        actor_distance = self._route_distance_to_anchor(actor, anchor)
        target_gap = float(pressure.get("value", 1.2))
        start_delay = float(runtime.get("start_delay_s", 0.0) or 0.0)
        # UnrealZoo's scripted BP speed command is not a cm/s world velocity;
        # the existing runtime traces calibrate it at roughly 2.5x for this
        # controller. Use the calibrated effective travel speed for ETA
        # synchronization, while retaining the configured command and the
        # realized speed in evidence.
        motion_scale = float(self.config.get("dynamic_navigation", {}).get("scripted_speed_world_scale", 2.5))
        evidence = actor.setdefault("runtime_evidence", {})
        evidence["eta_sync_target_gap_s"] = target_gap
        evidence["eta_sync_robot_speed_cm_s"] = robot_speed
        evidence["eta_sync_actor_travel_cm"] = actor_distance
        evidence["eta_sync_motion_scale"] = motion_scale
        if robot_distance is None or actor_distance is None or robot_speed < 30.0 or actor_speed <= 0.0:
            return False
        robot_eta = robot_distance / robot_speed
        effective_actor_speed = actor_speed * max(0.1, motion_scale)
        actor_eta = actor_distance / effective_actor_speed + start_delay
        evidence["eta_sync_actor_effective_speed_cm_s"] = effective_actor_speed
        evidence["eta_sync_robot_eta_s"] = float(robot_eta)
        evidence["eta_sync_actor_eta_s"] = float(actor_eta)
        evidence["eta_sync_trigger_step"] = int(step) if robot_eta <= actor_eta + target_gap else None
        return robot_eta <= actor_eta + target_gap

    def _robot_pose_at_paused_boundary(self, step):
        """Reuse this step's verified Gym pose; older runtimes keep the RPC."""
        clock = getattr(self, '_runtime_clock', None)
        base = getattr(self.sim_env, 'base_env', None)
        poses = getattr(base, 'obj_poses', None)
        tracker = getattr(base, 'tracker_id', None)
        players = getattr(base, 'player_list', ())
        readback = getattr(clock, 'consolidated_actor_poses', None)
        if (getattr(clock, 'consolidated_readback_enabled', False)
                and callable(readback) and readback([]) is not None
                and getattr(base, 'count_steps', None) == int(step) + 1
                and isinstance(tracker, int) and 0 <= tracker < len(players)
                and players[tracker] == getattr(self.sim_env, 'robot_name', None)
                and poses is not None and tracker < len(poses)):
            pose = poses[tracker]
            if (pose is not None and len(pose) >= 6
                    and all(math.isfinite(float(v)) for v in pose)):
                return list(pose)
        return self.sim_env.get_robot_pose()

    def _update_runtime_evidence(self, step, states):
        """Accumulate measurable event evidence without changing navigation."""
        if bool(self.config.get("pedestrian_only", False)):
            return
        if not states:
            return
        try:
            robot_pose = self._robot_pose_at_paused_boundary(step)
        except Exception:
            robot_pose = None
        if robot_pose is None or len(robot_pose) < 3:
            return
        if self._last_robot_pose is not None and self._last_robot_step is not None and int(step) > int(self._last_robot_step):
            elapsed_s = float(int(step) - int(self._last_robot_step)) * control_step_seconds(self.config)
            displacement = math.hypot(float(robot_pose[0]) - float(self._last_robot_pose[0]), float(robot_pose[1]) - float(self._last_robot_pose[1]))
            if elapsed_s > 0.0:
                self._robot_speed_cm_s = displacement / elapsed_s
        self._last_robot_pose = list(robot_pose)
        self._last_robot_step = int(step)
        by_name = {state.get("id"): state for state in states}
        for actor in self.actors:
            if actor.get("_despawned"):
                continue
            if actor.get("density_role") != "interaction":
                continue
            evidence = actor.setdefault("runtime_evidence", {})
            state = by_name.get(actor.get("name"), {})
            pose = state.get("pose")
            if pose is not None:
                distance = float(euclidean_distance(pose, robot_pose, xy_only=True))
                current = evidence.get("minimum_interaction_distance_cm")
                evidence["minimum_interaction_distance_cm"] = distance if current is None else min(float(current), distance)
                velocity = state.get("velocity_per_step") or []
                if len(velocity) >= 2:
                    measured_speed = float(np.hypot(float(velocity[0]), float(velocity[1]))) / control_step_seconds(self.config)
                    evidence["last_measured_speed_cm_s"] = measured_speed
                    evidence["observed_speed_max_cm_s"] = max(float(evidence.get("observed_speed_max_cm_s") or 0.0), measured_speed)
                event = actor.get("behavior_event") or {}
                anchor = event.get("anchor_xyz_cm")
                anchor_distance = self._distance_to_anchor(pose, anchor)
                robot_anchor_distance = self._distance_to_anchor(robot_pose, anchor)
                anchor_threshold_cm = 150.0
                if anchor_distance is not None and anchor_distance <= 450.0:
                    evidence["event_corridor_entered"] = True
                if evidence.get("actor_anchor_step") is None and anchor_distance is not None and anchor_distance <= anchor_threshold_cm:
                    evidence["actor_anchor_step"] = int(step)
                if evidence.get("robot_anchor_step") is None and robot_anchor_distance is not None and robot_anchor_distance <= anchor_threshold_cm:
                    evidence["robot_anchor_step"] = int(step)
                if evidence.get("actor_anchor_step") is not None and evidence.get("robot_anchor_step") is not None:
                    fps = 1. / control_step_seconds(self.config)
                    evidence["realized_anchor_gap_s"] = abs(
                        int(evidence["actor_anchor_step"]) - int(evidence["robot_anchor_step"])
                    ) / fps
                behavior_id = str(event.get("behavior_id") or "")
                if behavior_id in {"B3", "B7"} and len(robot_pose) >= 5:
                    yaw = math.radians(float(robot_pose[4]))
                    dx = float(pose[0]) - float(robot_pose[0])
                    dy = float(pose[1]) - float(robot_pose[1])
                    forward = dx * math.cos(yaw) + dy * math.sin(yaw)
                    lateral = abs(-dy * math.cos(yaw) + dx * math.sin(yaw))
                    if forward > -100.0 and lateral <= 400.0:
                        evidence["same_corridor"] = True
                        if distance <= 600.0:
                            previous = evidence.get("minimum_following_distance_cm")
                            evidence["minimum_following_distance_cm"] = distance if previous is None else min(float(previous), distance)
                            evidence["time_in_following_range_s"] = float(evidence.get("time_in_following_range_s") or 0.0) + control_step_seconds(self.config)
            evidence["last_step"] = int(step)

    def _interaction_acceptance(self, actor):
        evidence = actor.get("runtime_evidence") or {}
        behavior_id = str((actor.get("behavior_event") or {}).get("behavior_id") or "")
        if behavior_id in {"B1", "B2", "B4", "B5", "B6", "B8"}:
            return bool(
                evidence.get("event_corridor_entered")
                and evidence.get("minimum_interaction_distance_cm") is not None
                and float(evidence["minimum_interaction_distance_cm"]) <= 300.0
            )
        if behavior_id in {"B3", "B7"}:
            return bool(
                evidence.get("same_corridor")
                and evidence.get("minimum_following_distance_cm") is not None
                and float(evidence["minimum_following_distance_cm"]) <= 600.0
                and float(evidence.get("time_in_following_range_s") or 0.0) >= 0.5
            )
        return False

    def _activate_waiting_scripted_pedestrians(self, step):
        """Start event actors only when the robot reaches their local trigger."""
        if bool(self.config.get("pedestrian_only", False)):
            return []
        if not any(actor.get("nav_mode") == "waiting_trigger" for actor in self.actors):
            return []
        events = []
        try:
            robot_pose = self._robot_pose_at_paused_boundary(step)
        except Exception:
            robot_pose = None
        if robot_pose is None or len(robot_pose) < 3:
            return events
        robot_xyz = [float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])]
        for actor in self.actors:
            if actor.get("nav_mode") != "waiting_trigger":
                continue
            event_spec = actor.get("behavior_event") or {}
            trigger = event_spec.get("trigger") or {}
            anchor = event_spec.get("anchor_xyz_cm")
            if not anchor or len(anchor) < 2:
                continue
            distance = euclidean_distance(robot_xyz, [float(anchor[0]), float(anchor[1]), float(anchor[2])], xy_only=True)
            threshold_m = float(trigger.get("distance_to_anchor_m", 8.0))
            if str(event_spec.get("behavior_id")) == "B6" and bool(trigger.get("eta_sync")):
                if not self._b6_eta_sync_ready(actor, robot_xyz, step):
                    continue
            elif distance > threshold_m * 100.0:
                continue
            actor["_activation_step"] = int(step)
            evidence = actor.setdefault("runtime_evidence", {})
            evidence["trigger_step"] = int(step)
            evidence["trigger_distance_to_anchor_cm"] = float(distance)
            self._set_runtime_state(actor, "ACTIVE_INTERACTION", step)
            response = self._start_scripted_pedestrian(actor)
            events.append(
                {
                    "step": int(step),
                    "event": "behavior_event_triggered",
                    "actor": actor["name"],
                    "behavior_id": event_spec.get("behavior_id"),
                    "state_machine": event_spec.get("state_machine"),
                    "trigger": trigger,
                    "distance_to_anchor_cm": float(distance),
                    "runtime_evidence": self._runtime_evidence_payload(actor, step),
                    "nav_response": response,
                    "error": None,
                }
            )
        return events

    def _start_scripted_pedestrian(self, actor):
        pose = self._initial_pose.get(actor["name"])
        loc = actor.get("spawn_location") if pose is None else pose[:3]
        route = actor.get("route") or {}
        points = route.get("points") or []
        motion_mode = str(route.get("motion_mode", "pingpong")).lower()
        if motion_mode == "continuous_route":
            if len(points) < 2:
                raise ValueError(f"Continuous-route pedestrian {actor['name']} has fewer than two route points")
            route["_waypoint_index"] = 1
            actor["route"] = route
            actor.setdefault("runtime_evidence", {}).setdefault("journey_completed_step", None)
            actor.setdefault("runtime_evidence", {}).setdefault("despawned_step", None)
            actor.setdefault("runtime_evidence", {}).setdefault("journey_exit_error", None)
            goal = [float(v) for v in points[1][:3]]
            actor["nav_goal"] = goal
            target_yaw = yaw_to(loc, goal)
            self.api.set_obj_rotation(actor["name"], [0.0, float(target_yaw), 0.0])
            self._send_scripted_pedestrian_move(actor, 0.0)
            actor["nav_mode"] = "scripted_route"
            return {"primary": True, "mode": motion_mode, "target_yaw": float(target_yaw), "waypoint_index": 1}
        if motion_mode == "hold":
            actor["nav_goal"] = None
            actor["nav_mode"] = "holding"
            self._stop_scripted_pedestrian(actor)
            return {"primary": True, "mode": "hold", "state": "ACTIVE_INTERACTION"}
        if motion_mode == "hold_then_exit":
            hold_s = float((actor.get("episode_spec") or {}).get("hold_duration_s", 0.0) or 0.0)
            fps = 1. / control_step_seconds(self.config)
            activation_step = int(actor.get("_activation_step", 0))
            actor["_hold_until_step"] = activation_step + max(1, int(round(hold_s * fps)))
            actor["nav_goal"] = None
            actor["nav_mode"] = "holding"
            self._stop_scripted_pedestrian(actor)
            return {
                "primary": True,
                "mode": "hold_then_exit",
                "state": "ACTIVE_INTERACTION",
                "hold_duration_s": hold_s,
                "hold_until_step": actor["_hold_until_step"],
            }
        if motion_mode in {"one_shot", "hold_then_exit"}:
            if len(points) < 2:
                raise ValueError(f"One-shot pedestrian {actor['name']} has fewer than two route points")
            route["_waypoint_index"] = 1
            actor["route"] = route
            goal = [float(v) for v in points[1][:3]]
        else:
            goal = actor.get("nav_goal")
            if goal is None:
                raise ValueError(f"Scripted pedestrian {actor['name']} has no route goal")
        actor["nav_goal"] = goal
        target_yaw = yaw_to(loc, goal)
        self.api.set_obj_rotation(actor["name"], [0.0, float(target_yaw), 0.0])
        self._send_scripted_pedestrian_move(actor, 0.0)
        actor["nav_mode"] = "scripted_route"
        return {"primary": True, "mode": motion_mode, "target_yaw": float(target_yaw), "waypoint_index": route.get("_waypoint_index")}

    def _update_scripted_pedestrians(self, step, by_name, states_fresh):
        events = []
        for actor in self.actors:
            if actor["kind"] not in ("human", "animal"):
                continue
            if actor.get("_despawned"):
                continue
            if actor.get("nav_mode") == "holding" and actor.get("_hold_until_step") is not None:
                if int(step) < int(actor["_hold_until_step"]):
                    self._stop_scripted_pedestrian(actor)
                    continue
                events.append(self._release_held_scripted_pedestrian(actor, step))
            if actor.get("nav_mode") != "scripted_route":
                continue
            activation_step = actor.get("_activation_step")
            if activation_step is not None:
                delay_s = float((actor.get("episode_spec") or {}).get("start_delay_s", 0.0) or 0.0)
                fps = 1. / control_step_seconds(self.config)
                delay_steps = int(round(delay_s * fps))
                if int(step) < int(activation_step) + delay_steps:
                    self._stop_scripted_pedestrian(actor)
                    continue
                evidence = actor.setdefault("runtime_evidence", {})
                if evidence.get("movement_start_step") is None:
                    evidence["movement_start_step"] = int(step)
                    evidence["actual_start_delay_s"] = float(int(step) - int(activation_step)) / fps
            if states_fresh:
                state = by_name.get(actor["name"], {})
                pose = state.get("pose")
                goal = actor.get("nav_goal")
                if pose is not None and goal is not None:
                    nav_cfg = self.config.get("dynamic_navigation", {})
                    tolerance = float(nav_cfg.get("pedestrian_route_goal_tolerance", 70.0))
                    distance = euclidean_distance(pose, goal, xy_only=True)
                    if distance <= tolerance:
                        # Candidate routes are intentionally sampled densely for
                        # offline geometry/interaction verification (often
                        # 25--50 cm per point), while the UE controller accepts
                        # a goal inside a much larger tolerance.  Advancing only
                        # one point per frame can therefore issue a rapid stream
                        # of already-reached goals and destabilize turns and
                        # local avoidance.  The runtime adapter may consume a
                        # bounded run of reached intermediate points in one
                        # update, preserving the authored polyline and all
                        # interaction metadata.  The default remains one point
                        # for backwards compatibility.
                        max_skips = int(nav_cfg.get("pedestrian_route_max_reached_waypoint_skips", 0))
                        advances = 0
                        while distance <= tolerance and advances <= max(0, max_skips):
                            route_event = self._advance_scripted_route_goal(actor, step, pose, "reached_goal")
                            events.append(route_event)
                            advances += 1
                            if route_event.get("behavior_event_cleared"):
                                events.append(self._behavior_event_cleared(actor, step))
                            if (route_event.get("nav_response") or {}).get("completed"):
                                break
                            goal = actor.get("nav_goal")
                            if goal is None:
                                break
                            distance = euclidean_distance(pose, goal, xy_only=True)
                        continue
                    stuck_event = self._detect_route_stuck(actor, state, step, tolerance)
                    if stuck_event is not None:
                        events.append(stuck_event)
                        route_event = self._advance_scripted_route_goal(actor, step, pose, "stuck_recover")
                        events.append(route_event)
                        if route_event.get("behavior_event_cleared"):
                            events.append(self._behavior_event_cleared(actor, step))
                        continue
                    target_yaw = yaw_to(pose, goal)
                    delta_yaw = angle_diff_deg(target_yaw, pose[4])
                    self._send_scripted_pedestrian_move(actor, delta_yaw, events, step)
                    continue
            self._send_scripted_pedestrian_move(actor, 0.0, events, step)
        return events

    def _release_held_scripted_pedestrian(self, actor, step):
        """Transition a triggered interaction from occupancy to its exit path."""
        route = actor.get("route") or {}
        points = route.get("points") or []
        actor.pop("_hold_until_step", None)
        actor["nav_mode"] = "scripted_route"
        evidence = actor.setdefault("runtime_evidence", {})
        evidence["release_step"] = int(step)
        self._set_runtime_state(actor, "CLEAR_EVENT_ZONE", step)
        route["_waypoint_index"] = 1
        actor["route"] = route
        goal = [float(v) for v in points[1][:3]] if len(points) >= 2 else None
        actor["nav_goal"] = goal
        response = {"primary": True, "state": "CLEAR_EVENT_ZONE", "waypoint_index": 1, "goal": goal}
        if goal is not None:
            try:
                pose = self._last_pose.get(actor["name"]) or self._initial_pose.get(actor["name"])
                if pose is not None:
                    target_yaw = yaw_to(pose[:3], goal)
                    delta_yaw = angle_diff_deg(target_yaw, pose[4])
                    self._send_scripted_pedestrian_move(actor, delta_yaw)
                    response["target_yaw"] = float(target_yaw)
            except Exception as err:
                actor["last_update_error"] = str(err)
        return {
            "step": int(step),
            "event": "behavior_event_clear_started",
            "actor": actor["name"],
            "behavior_id": (actor.get("behavior_event") or {}).get("behavior_id"),
            "state_machine": (actor.get("behavior_event") or {}).get("state_machine"),
            "runtime_evidence": self._runtime_evidence_payload(actor, step),
            "nav_response": response,
            "error": None,
        }

    def _behavior_event_cleared(self, actor, step):
        evidence = actor.setdefault("runtime_evidence", {})
        evidence["clear_step"] = int(step)
        evidence["interaction_acceptance_pass"] = self._interaction_acceptance(actor)
        self._set_runtime_state(actor, "EXIT_OR_HOLD", step)
        return {
            "step": int(step),
            "event": "behavior_event_cleared",
            "actor": actor["name"],
            "behavior_id": (actor.get("behavior_event") or {}).get("behavior_id"),
            "state_machine": (actor.get("behavior_event") or {}).get("state_machine"),
            "runtime_evidence": self._runtime_evidence_payload(actor, step),
            "error": None,
        }

    def _advance_scripted_route_goal(self, actor, step, pose, reason):
        route = actor.get("route") or {}
        points = route.get("points") or []
        event = {
            "step": step,
            "event": "pedestrian_scripted_route_goal",
            "actor": actor["name"],
            "kind": actor["kind"],
            "reason": reason,
            "route_id": route.get("id"),
            "goal": None,
            "nav_command": "scripted_route",
            "nav_response": None,
            "error": None,
        }
        if len(points) < 2:
            event["error"] = "missing_route_points"
            return event
        motion_mode = str(route.get("motion_mode", "")).lower()
        if motion_mode == "continuous_route":
            current_index = int(route.get("_waypoint_index", 1))
            next_index = current_index + 1
            if next_index >= len(points):
                actor["nav_goal"] = None
                actor["nav_mode"] = "journey_exited"
                actor.setdefault("runtime_evidence", {})["journey_completed_step"] = int(step)
                self._stop_scripted_pedestrian(actor)
                event["goal"] = None
                event["nav_response"] = {"primary": True, "completed": True, "state": "JOURNEY_COMPLETE", "no_reverse": True}
                if (actor.get("episode_spec") or {}).get("despawn_allowed") and (actor.get("episode_spec") or {}).get("exit_policy") == "outside_task_corridor":
                    self._despawn_scripted_pedestrian(actor, step, event)
                return event
            route["_waypoint_index"] = next_index
            goal = [float(v) for v in points[next_index][:3]]
            actor["route"] = route
            actor["nav_goal"] = goal
            event["goal"] = goal
            try:
                target_yaw = yaw_to(pose[:3], goal)
                delta_yaw = angle_diff_deg(target_yaw, pose[4])
                self._send_scripted_pedestrian_move(actor, delta_yaw)
                event["nav_response"] = {"primary": True, "target_yaw": float(target_yaw), "delta_yaw": float(delta_yaw), "waypoint_index": next_index, "no_reverse": True}
            except Exception as err:
                actor["nav_mode"] = "scripted_route_error"
                actor["last_nav_error"] = str(err)
                event["error"] = str(err)
            return event
        if str(route.get("motion_mode", "")).lower() in {"one_shot", "hold_then_exit"}:
            current_index = int(route.get("_waypoint_index", 1))
            next_index = current_index + 1
            if next_index >= len(points):
                actor["nav_goal"] = None
                actor["nav_mode"] = "scripted_route_complete"
                self._stop_scripted_pedestrian(actor)
                event["goal"] = None
                event["nav_response"] = {"primary": True, "completed": True, "state": "EXIT"}
                if actor.get("density_role") == "interaction" and actor.get("behavior_event"):
                    event["behavior_event_cleared"] = True
                return event
            route["_waypoint_index"] = next_index
            goal = [float(v) for v in points[next_index][:3]]
            actor["route"] = route
            actor["nav_goal"] = goal
            event["goal"] = goal
            try:
                target_yaw = yaw_to(pose[:3], goal)
                delta_yaw = angle_diff_deg(target_yaw, pose[4])
                self._send_scripted_pedestrian_move(actor, delta_yaw)
                event["nav_response"] = {"primary": True, "target_yaw": float(target_yaw), "delta_yaw": float(delta_yaw), "waypoint_index": next_index}
            except Exception as err:
                actor["nav_mode"] = "scripted_route_error"
                actor["last_nav_error"] = str(err)
                event["error"] = str(err)
            return event
        direction = -int(route.get("direction", 1) or 1)
        route["direction"] = direction
        goal = [float(v) for v in (points[-1] if direction > 0 else points[0])[:3]]
        actor["route"] = route
        actor["nav_goal"] = goal
        event["goal"] = goal
        try:
            target_yaw = yaw_to(pose[:3], goal)
            delta_yaw = angle_diff_deg(target_yaw, pose[4])
            self._send_scripted_pedestrian_move(actor, delta_yaw)
            event["nav_response"] = {"primary": True, "target_yaw": float(target_yaw), "delta_yaw": float(delta_yaw)}
        except Exception as err:
            actor["nav_mode"] = "scripted_route_error"
            actor["last_nav_error"] = str(err)
            event["error"] = str(err)
        return event

    def _despawn_scripted_pedestrian(self, actor, step, event):
        """Destroy a completed independent journey without introducing a loop."""
        evidence = actor.setdefault("runtime_evidence", {})
        try:
            self.api.destroy_obj(actor["name"])
            actor["_despawned"] = True
            actor["nav_mode"] = "journey_exited_despawned"
            evidence["despawned_step"] = int(step)
            event["nav_response"]["despawned"] = True
        except Exception as err:
            self._stop_scripted_pedestrian(actor)
            actor["nav_mode"] = "journey_exit_error"
            actor["last_nav_error"] = str(err)
            evidence["journey_exit_error"] = str(err)
            event["error"] = f"despawn_failed: {err}"

    def _send_scripted_pedestrian_move(self, actor, delta_yaw, events=None, step=None):
        nav_cfg = self.config.get("dynamic_navigation", {})
        episode_speed = (actor.get("episode_spec") or {}).get("speed_cm_s")
        speed = float(episode_speed if episode_speed is not None else nav_cfg.get("pedestrian_scripted_speed", self._actor_speed(actor)))
        # Optional runtime-only calibration for UE scripted control.  Candidate
        # episode speeds remain authoritative; this knob is used only by
        # lifecycle diagnostics to reduce endpoint overshoot on coarse frames.
        speed *= float(nav_cfg.get("pedestrian_scripted_speed_scale", 1.0))
        max_turn = float(nav_cfg.get("pedestrian_scripted_max_turn", 30.0))
        turn = float(np.clip(delta_yaw, -max_turn, max_turn))
        try:
            self.api.set_move_bp(actor["name"], [turn, speed])
        except Exception as err:
            actor["last_update_error"] = str(err)
            if events is not None:
                events.append({"step": step, "event": "pedestrian_scripted_control_error", "actor": actor["name"], "error": str(err)})

    def _stop_scripted_pedestrian(self, actor):
        try:
            self.api.set_move_bp(actor["name"], [0.0, 0.0])
        except Exception as err:
            actor["last_update_error"] = str(err)

    def _actor_speed(self, actor):
        episode_speed = (actor.get("episode_spec") or {}).get("speed_cm_s")
        if episode_speed is not None:
            return float(episode_speed)
        speed_range = self.config.get("dynamic_agents", {}).get(actor["kind"], {}).get("speed_range", [80.0, 80.0])
        return float(sum(float(v) for v in speed_range[:2]) / 2.0)

    def _detect_route_stuck(self, actor, state, step, goal_tolerance):
        pose = state.get("pose") if state else None
        goal_distance = state.get("goal_distance") if state else None
        if pose is None or goal_distance is None or float(goal_distance) <= goal_tolerance:
            self._stuck_tracker.pop(actor["name"], None)
            return None
        nav_cfg = self.config.get("dynamic_navigation", {})
        stuck_cfg = nav_cfg.get("pedestrian_stuck_recovery", {})
        if not bool(stuck_cfg.get("enabled", True)):
            return None
        window_steps = int(stuck_cfg.get("window_steps", 30))
        min_displacement = float(stuck_cfg.get("min_displacement", 40.0))
        tracker = self._stuck_tracker.get(actor["name"])
        if tracker is None or step - int(tracker["step"]) >= window_steps:
            if tracker is not None:
                displacement = euclidean_distance(pose, tracker["pose"], xy_only=True)
                if displacement < min_displacement:
                    self._stuck_tracker[actor["name"]] = {"step": step, "pose": pose}
                    return {
                        "step": step,
                        "event": "pedestrian_stuck_detected",
                        "actor": actor["name"],
                        "kind": actor["kind"],
                        "displacement_cm": float(displacement),
                        "window_steps": window_steps,
                        "goal_distance_cm": float(goal_distance),
                    }
            self._stuck_tracker[actor["name"]] = {"step": step, "pose": pose}
        return None

    def _advance_route_goal(self, actor, step, reason):
        route = actor.get("route") or {}
        points = route.get("points") or []
        event = {
            "step": step,
            "event": "pedestrian_route_goal",
            "actor": actor["name"],
            "kind": actor["kind"],
            "reason": reason,
            "route_id": route.get("id"),
            "goal": None,
            "nav_command": "nav_to_goal_bypath",
            "nav_response": None,
            "error": None,
        }
        if len(points) < 2:
            event["error"] = "missing_route_points"
            return event
        direction = -int(route.get("direction", 1) or 1)
        route["direction"] = direction
        goal = [float(v) for v in (points[-1] if direction > 0 else points[0])[:3]]
        actor["route"] = route
        actor["nav_goal"] = goal
        event["goal"] = goal
        try:
            try:
                self.api.client.request(f"vbp {actor['name']} set_stop", -1)
            except Exception:
                pass
            event["nav_response"] = self._send_nav_command(actor["name"], goal, "nav_to_goal_bypath")
            actor["last_nav_step"] = step
            actor["nav_mode"] = "episode_navmesh_route"
        except Exception as err:
            actor["nav_mode"] = "route_nav_error"
            actor["last_nav_error"] = str(err)
            event["error"] = str(err)
        return event

    def update(self, step):
        speed_default = self.config.get("diagnostic_probe", {}).get("actor_speed", 80.0)
        for idx, actor in enumerate(self.actors):
            speed_range = self.config["dynamic_agents"].get(actor["kind"], {}).get("speed_range", [speed_default, speed_default])
            speed = float(sum(speed_range) / 2.0)
            if actor["kind"] == "car":
                speed = min(speed, 160.0)
            direction = 1 if (step // 40) % 2 == 0 else -1
            yaw = actor["spawn_yaw"] if direction > 0 else actor["spawn_yaw"] + 180.0
            try:
                self.api.set_obj_rotation(actor["name"], [0.0, yaw, 0.0])
                if actor["kind"] == "car":
                    self.api.set_move_bp(actor["name"], [0.35, 0.0])
                else:
                    self.api.set_move_bp(actor["name"], [0.0, speed])
            except Exception as err:
                actor["last_update_error"] = str(err)

    def snapshot_states(self):
        states = []
        for actor in self.actors:
            if actor.get("_despawned"):
                continue
            pose = None
            velocity = [0.0, 0.0, 0.0]
            try:
                pose = self.api.get_obj_pose(actor["name"])
                last = self._last_pose.get(actor["name"])
                if last is not None:
                    velocity = [float(pose[i] - last[i]) for i in range(3)]
                self._last_pose[actor["name"]] = pose
            except Exception as err:
                actor["last_pose_error"] = str(err)
            goal = actor.get("nav_goal")
            goal_distance = None if pose is None or goal is None else float(euclidean_distance(pose, goal))
            states.append(
                {
                    "id": actor["name"],
                    "type": actor["kind"],
                    "nav_mode": actor.get("nav_mode"),
                    "pose": pose,
                    "goal": goal,
                    "goal_distance": goal_distance,
                    "velocity_per_step": velocity,
                    "heading": None if pose is None else float(pose[4]),
                }
            )
        return states

    def snapshot_states_incremental(self, step, query_every):
        """Spread actor pose queries across *query_every* steps to avoid a spike."""
        if not self.actors:
            return [], True

        n = len(self.actors)
        if not hasattr(self, "_cached_states") or len(self._cached_states) != n:
            self._cached_states = [
                {
                    "id": a["name"],
                    "type": a["kind"],
                    "nav_mode": a.get("nav_mode"),
                    "pose": None,
                    "goal": a.get("nav_goal"),
                    "goal_distance": None,
                    "velocity_per_step": [0.0, 0.0, 0.0],
                    "heading": None,
                }
                for a in self.actors
            ]
            self._snapshot_cursor = 0
            self._snapshot_cycle_start = -1

        if step == 0 or step % query_every == 0:
            self._snapshot_cycle_start = step

        if self._snapshot_cycle_start < 0:
            return [state for state in self._cached_states if not next((a.get("_despawned") for a in self.actors if a.get("name") == state.get("id")), False)], False

        batch = max(1, (n + query_every - 1) // query_every)
        queried_any = False

        # The official per-step dynamic benchmark uses query_every=1.  The
        # old loop called get_obj_pose() once per actor, which creates one
        # synchronous UnrealCV round trip per actor (and each get_obj_pose()
        # is itself a two-command batch).  Character_API can fetch all object
        # poses in one request when no camera IDs are supplied.  Keep the
        # per-actor fallback below for lightweight/mock APIs and older Gym
        # installations that do not expose get_pose_img_batch().
        if int(query_every) == 1:
            itinerary_time = (self._activity_time_s(step, refresh=True)
                              if self.config.get('dynamic_navigation', {}).get('clock_policy') == 'ue_motion_windows_v1'
                              else None)
            active_indices = [
                index for index, actor in enumerate(self.actors)
                if not actor.get("_despawned")
                and (itinerary_time is None
                     or actor.get('episode_spec', {}).get('activity', {}).get('protocol_version') != 2
                     or activity_state_at(actor['episode_spec'], itinerary_time)['present'])
            ]
            batched_poses = None
            runtime_clock = getattr(self, '_runtime_clock', None)
            if active_indices and runtime_clock is not None:
                names = [self.actors[index]["name"] for index in active_indices]
                batched_poses = runtime_clock.consolidated_actor_poses(names)
            if (active_indices and batched_poses is None
                    and hasattr(self.api, "get_pose_img_batch")):
                names = [self.actors[index]["name"] for index in active_indices]
                try:
                    result = self.api.get_pose_img_batch(
                        names,
                        [],
                        [False, False, False, False],
                    )
                    batched_poses = result[0] if isinstance(result, tuple) else None
                    if batched_poses is None or len(batched_poses) != len(names):
                        raise ValueError(
                            "batched pose response length mismatch: "
                            f"expected={len(names)} actual={None if batched_poses is None else len(batched_poses)}"
                        )
                except Exception:
                    # Fall back to the original per-actor calls.  This keeps
                    # snapshotting usable with older UnrealZoo APIs and
                    # preserves the existing missing-pose behavior.
                    batched_poses = None

            if batched_poses is not None:
                pose_by_index = dict(zip(active_indices, batched_poses))
                for idx in active_indices:
                    actor = self.actors[idx]
                    pose = pose_by_index[idx]
                    last = self._last_pose.get(actor["name"])
                    velocity = [
                        float(pose[i] - last[i]) for i in range(3)
                    ] if last is not None and pose is not None else [0.0, 0.0, 0.0]
                    if pose is not None:
                        self._last_pose[actor["name"]] = pose
                    goal = actor.get("nav_goal")
                    self._cached_states[idx].update(
                        pose=pose,
                        goal=goal,
                        goal_distance=None if pose is None or goal is None else float(euclidean_distance(pose, goal)),
                        velocity_per_step=velocity,
                        heading=None if pose is None else float(pose[4]),
                        nav_mode=actor.get("nav_mode"),
                    )
                queried_any = bool(active_indices)
            else:
                for idx in active_indices:
                    actor = self.actors[idx]
                    try:
                        pose = self.api.get_obj_pose(actor["name"])
                        last = self._last_pose.get(actor["name"])
                        velocity = [
                            float(pose[i] - last[i]) for i in range(3)
                        ] if last is not None else [0.0, 0.0, 0.0]
                        self._last_pose[actor["name"]] = pose
                    except Exception:
                        pose = self._cached_states[idx]["pose"]
                        velocity = [0.0, 0.0, 0.0]
                    goal = actor.get("nav_goal")
                    self._cached_states[idx].update(
                        pose=pose,
                        goal=goal,
                        goal_distance=None if pose is None or goal is None else float(euclidean_distance(pose, goal)),
                        velocity_per_step=velocity,
                        heading=None if pose is None else float(pose[4]),
                        nav_mode=actor.get("nav_mode"),
                    )
                queried_any = bool(active_indices)

            for idx, actor in enumerate(self.actors):
                if actor.get("_despawned") or idx not in active_indices:
                    self._cached_states[idx].update(
                        nav_mode=actor.get("nav_mode"),
                        pose=None,
                        goal=None,
                        goal_distance=None,
                    )
            self._snapshot_cursor = 0
            self._snapshot_cycle_start = step + 1
            return [
                state for state in self._cached_states
                if not next((a.get("_despawned") for a in self.actors if a.get("name") == state.get("id")), False)
            ], True

        for _ in range(batch):
            if self._snapshot_cursor >= n:
                break
            idx = self._snapshot_cursor
            actor = self.actors[idx]
            self._snapshot_cursor += 1
            if actor.get("_despawned"):
                self._cached_states[idx].update(nav_mode=actor.get("nav_mode"), pose=None, goal=None, goal_distance=None)
                continue
            try:
                pose = self.api.get_obj_pose(actor["name"])
                last = self._last_pose.get(actor["name"])
                velocity = [float(pose[i] - last[i]) for i in range(3)] if last is not None else [0.0, 0.0, 0.0]
                self._last_pose[actor["name"]] = pose
            except Exception:
                pose = self._cached_states[idx]["pose"]
                velocity = [0.0, 0.0, 0.0]
            goal = actor.get("nav_goal")
            self._cached_states[idx].update(
                pose=pose,
                goal=goal,
                goal_distance=None if pose is None or goal is None else float(euclidean_distance(pose, goal)),
                velocity_per_step=velocity,
                heading=None if pose is None else float(pose[4]),
                nav_mode=actor.get("nav_mode"),
            )
            queried_any = True

        done = self._snapshot_cursor >= n
        if done:
            self._snapshot_cursor = 0
            self._snapshot_cycle_start = step + 1

        return [state for state in self._cached_states if not next((a.get("_despawned") for a in self.actors if a.get("name") == state.get("id")), False)], done

    def _spawn_one(self, kind, name, loc, yaw, idx):
        tpl = self._template(kind)
        asset_path = self._asset_path(kind, idx)
        color = next(self._color_cycle)
        scale = self._scale(kind, tpl)
        self.api.new_obj_fromPath(asset_path, name, [float(v) for v in loc[:3]], [0.0, float(yaw), 0.0])
        time.sleep(0.05)
        self.api.set_obj_scale(name, scale)
        self.api.set_obj_color(name, color)
        try:
            self.api.set_random(name, 0)
        except Exception:
            pass
        try:
            self.api.set_interval(name, self.base_env.interval)
        except Exception:
            pass
        try:
            self.api.set_phy(name, 0 if kind in ("human", "animal") else 1)
        except Exception:
            pass
        rvo_event = self._configure_rvo_avoidance(name, kind)
        skip_appearance = bool(
            self.config.get("dynamic_agents", {}).get(kind, {}).get("skip_appearance_assignment", False)
        )
        if kind == "animal" and not skip_appearance:
            app_ids = self.config["dynamic_agents"]["animal"].get("appearance_ids", [0])
            self.api.set_animal_appearance(name, int(app_ids[idx % len(app_ids)]))
        elif kind == "human" and not skip_appearance:
            app_ids = self.config["dynamic_agents"]["human"].get("appearance_ids", [1])
            self.api.set_appearance(name, int(app_ids[idx % len(app_ids)]))
        return {
            "name": name,
            "kind": kind,
            "color_rgb": color,
            "spawn_location": [float(v) for v in loc[:3]],
            "spawn_yaw": float(yaw),
            "scale": scale,
            "asset_path": asset_path,
            "rvo_avoidance": rvo_event,
        }

    def _configure_rvo_avoidance(self, actor_name, actor_kind):
        cfg = self.config.get("rvo_avoidance", {})
        mode = str(cfg.get("mode", "unchanged")).lower()
        if mode == "unchanged":
            return None
        scope = str(cfg.get("scope", "all")).lower()
        applies = scope == "all" or (scope == "actors" and actor_kind != "robot") or (
            scope == "robot" and actor_kind == "robot"
        )
        if not applies:
            return None
        state = 0 if mode == "disable" else 1
        event = {
            "event": "rvo_avoidance_config",
            "actor": actor_name,
            "actor_kind": actor_kind,
            "mode": mode,
            "scope": scope,
            "state": state,
            "command": f"vbp {actor_name} set_rvoAvoidance {state}",
            "response": None,
            "error": None,
        }
        try:
            event["response"] = self.api.client.request(event["command"], -1)
            print(
                f"RVO avoidance {mode} actor={actor_name} kind={actor_kind} "
                f"response={event['response']}"
            )
        except Exception as err:
            event["error"] = str(err)
            print(f"Warning: failed to configure RVO avoidance for {actor_name}: {err}")
        return event

    def _assign_nav_goal(self, actor, radius_max, radius_min):
        event = {
            "event": "dynamic_nav_goal",
            "actor": actor["name"],
            "kind": actor["kind"],
            "goal": None,
            "nav_command": None,
            "nav_response": None,
            "error": None,
        }
        try:
            if actor["kind"] == "car":
                command = self.config["dynamic_agents"]["car"].get("navigation_mode", "scripted_route")
                if command == "nav_random":
                    goal = None
                elif command == "generated_nav_to_goal":
                    goal = self._generate_nav_goal(actor["name"], radius_max, radius_min)
                    command = "nav_to_goal"
                else:
                    goal = self._car_nav_goal(actor)
            else:
                goal = self._generate_nav_goal(actor["name"], radius_max, radius_min)
                command = "nav_to_goal_bypath"
            event["goal"] = goal
            event["nav_command"] = command
            if command == "scripted_route":
                event["nav_response"] = {"primary": True, "route": actor.get("car_route", {}).get("name")}
            elif command == "nav_random":
                event["nav_response"] = self._send_nav_random(actor["name"])
            else:
                event["nav_response"] = self._send_nav_command(actor["name"], goal, command)
            actor["nav_goal"] = goal
            actor["nav_mode"] = command if actor["kind"] == "car" else "navmesh"
        except Exception as err:
            actor["nav_mode"] = "nav_error"
            actor["last_nav_error"] = str(err)
            event["error"] = str(err)
        return event

    def _update_scripted_cars_if_needed(self, step, states):
        events = []
        nav_cfg = self.config.get("dynamic_navigation", {})
        car_cfg = nav_cfg.get("car_fallback", {})
        fallback_allowed = bool(car_cfg.get("enabled", True))
        grace_steps = int(car_cfg.get("grace_steps", 20))
        move_threshold = float(car_cfg.get("move_threshold", 150.0))
        throttle = float(car_cfg.get("straight_throttle", 1.0))
        control_params = car_cfg.get("control_params", [0.0, 0.45])
        control_every = max(1, int(car_cfg.get("control_every", 5)))
        max_tilt = float(car_cfg.get("max_tilt_deg", 25.0))
        max_z_delta = float(car_cfg.get("max_z_delta", 80.0))
        stop_distance = float(car_cfg.get("route_goal_tolerance", 350.0))
        by_name = {state["id"]: state for state in states}
        for actor in self.actors:
            if actor["kind"] != "car":
                continue
            if not fallback_allowed and actor.get("nav_mode") != "scripted_route":
                continue
            route = self._car_routes.get(actor["name"])
            state = by_name.get(actor["name"])
            pose = None if state is None else state.get("pose")
            if route is None or pose is None:
                continue
            if route.get("fallback_base_z") is None:
                route["fallback_base_z"] = float(pose[2])
            if route.get("scripted_stopped"):
                self._safe_set_move(actor["name"], [0.0, 0.0], events, step, "car_stop_error")
                continue
            goal = actor.get("nav_goal")
            if goal is not None and euclidean_distance(pose, goal, xy_only=True) <= stop_distance:
                route["scripted_stopped"] = True
                actor["nav_mode"] = "scripted_route_complete"
                events.append(
                    {
                        "step": step,
                        "event": "car_scripted_route_complete",
                        "actor": actor["name"],
                        "goal_distance_cm": euclidean_distance(pose, goal, xy_only=True),
                    }
                )
                self._safe_set_move(actor["name"], [0.0, 0.0], events, step, "car_stop_error")
                continue
            displacement = self._actor_displacement(actor["name"], pose)
            if not route["fallback_enabled"] and not route.get("scripted_route") and step >= grace_steps and displacement < move_threshold:
                route["fallback_enabled"] = True
                route["control_pending"] = True
                route["fallback_base_z"] = float(pose[2])
                actor["nav_mode"] = "scripted_straight"
                events.append(
                    {
                        "step": step,
                        "event": "car_nav_fallback_enabled",
                        "actor": actor["name"],
                        "displacement_cm": displacement,
                        "reason": "nav_to_goal accepted but car did not move enough",
                        "scripted_mode": "straight",
                    }
                )
                try:
                    self.api.client.request(f"vbp {actor['name']} set_stop", -1)
                except Exception:
                    pass
            if route["fallback_enabled"]:
                if step % control_every != 0 and not route.get("control_pending", False):
                    continue
                route["control_pending"] = False
                stable, reason = self._is_car_pose_stable(pose, route, max_tilt, max_z_delta)
                if not stable:
                    route["fallback_enabled"] = False
                    route["scripted_stopped"] = True
                    actor["nav_mode"] = "scripted_stopped_unstable"
                    events.append(
                        {
                            "step": step,
                            "event": "car_scripted_stopped_unstable",
                            "actor": actor["name"],
                            "pose": pose,
                            "reason": reason,
                        }
                    )
                    self._safe_set_move(actor["name"], [0.0, 0.0], events, step, "car_stop_error")
                    continue
                if route.get("scripted_route"):
                    params = [float(v) for v in control_params[:2]]
                else:
                    params = [0.0, throttle]
                self._safe_set_move(actor["name"], params, events, step, "car_scripted_control_error")
        return events

    def _safe_set_move(self, name, params, events, step, event_name):
        try:
            self.api.set_move_bp(name, params)
        except Exception as err:
            events.append({"step": step, "event": event_name, "actor": name, "error": str(err)})

    def _build_car_routes(self):
        routes = {}
        for actor in self.actors:
            if actor["kind"] != "car":
                continue
            routes[actor["name"]] = {
                "fallback_enabled": actor.get("nav_mode") == "scripted_route",
                "scripted_route": actor.get("nav_mode") == "scripted_route",
                "scripted_stopped": False,
                "fallback_base_z": None,
                "control_pending": True,
            }
        return routes

    def _snapshot_pose_dict(self):
        poses = {}
        for actor in self.actors:
            try:
                poses[actor["name"]] = self.api.get_obj_pose(actor["name"])
            except Exception:
                poses[actor["name"]] = None
        return poses

    def _actor_displacement(self, name, pose):
        initial = self._initial_pose.get(name)
        if initial is None or pose is None:
            return 0.0
        return float(euclidean_distance(pose, initial))

    def _is_car_pose_stable(self, pose, route, max_tilt, max_z_delta):
        if pose is None or len(pose) < 6:
            return False, "missing_pose"
        pitch = abs(float(pose[3]))
        roll = abs(float(pose[5]))
        if pitch > max_tilt or roll > max_tilt:
            return False, f"tilt_exceeded:pitch={pitch:.1f},roll={roll:.1f},max={max_tilt:.1f}"
        base_z = route.get("fallback_base_z")
        if base_z is not None and abs(float(pose[2]) - float(base_z)) > max_z_delta:
            return False, f"z_delta_exceeded:z={float(pose[2]):.1f},base={float(base_z):.1f},max_delta={max_z_delta:.1f}"
        return True, None

    def _generate_nav_goal(self, actor_name, radius_max, radius_min):
        res = self.api.client.request(f"vbp {actor_name} generate_nav_goal {float(radius_max)} {float(radius_min)}")
        return self._parse_vector_response(res)

    def _car_nav_goal(self, actor):
        route = actor.get("car_route")
        if route and route.get("goal"):
            return [float(v) for v in route["goal"][:3]]
        anchors = self.config.get("zones", {}).get("waypoint_anchors", {}).get("road_lane") or []
        if len(anchors) < 2:
            raise ValueError("Need at least two road_lane anchors for car navigation")
        spawn = np.asarray(actor.get("spawn_location", anchors[0])[:3], dtype=np.float32)
        candidates = [[float(v) for v in anchor[:3]] for anchor in anchors]
        candidates.sort(key=lambda point: -float(np.linalg.norm(np.asarray(point, dtype=np.float32)[:2] - spawn[:2])))
        return candidates[0]

    def _car_spawn_pose(self, idx):
        car_cfg = self.config["dynamic_agents"].get("car", {})
        routes = car_cfg.get("routes") or []
        if routes:
            route = dict(routes[idx % len(routes)])
            spawn = [float(v) for v in route["spawn"][:3]]
            goal = [float(v) for v in route["goal"][:3]]
            route["goal"] = goal
            yaw = float(route.get("yaw", yaw_to(spawn, goal)))
            return spawn, yaw, route
        anchors = self.config.get("zones", {}).get("waypoint_anchors", {}).get("road_lane") or []
        if not anchors:
            raise ValueError("No road_lane anchors or car routes configured")
        spawn = [float(v) for v in anchors[idx % len(anchors)][:3]]
        goal = [float(v) for v in anchors[(idx + 1) % len(anchors)][:3]]
        return spawn, yaw_to(spawn, goal), {"name": "legacy_road_lane_anchor", "goal": goal}

    def _sample_path_spawn(self, kind, path, path_anchors, width, existing_actors):
        if not path:
            raise ValueError("Cannot spawn dynamic actor from empty reference path")
        safety = self.config.get("interaction_corridor", {}).get("spawn_safety", {})
        attempts = int(safety.get("max_attempts_per_actor", 64))
        min_actor_dist = float(safety.get("min_distance_between_agents", 320.0))
        min_robot_dist = float(self.config.get("interaction_corridor", {}).get("min_distance_to_robot_spawn", 900.0))
        anchors = path_anchors if path_anchors else list(range(len(path)))
        best = None
        best_score = -1.0
        for _ in range(attempts):
            anchor_idx = self.rng.choice(anchors)
            lateral = self._sample_lateral(kind, width, safety)
            loc, yaw = offset_from_path_anchor(path, anchor_idx, lateral)
            score = self._spawn_clearance_score(loc, existing_actors, path[0])
            if score > best_score:
                best = (loc, yaw)
                best_score = score
            if euclidean_distance(loc, path[0], xy_only=True) < min_robot_dist:
                continue
            if not self._is_far_from_existing(loc, existing_actors, min_actor_dist):
                continue
            return loc, yaw
        if best is not None:
            return best
        anchor_idx = anchors[min(len(anchors) - 1, len(anchors) // 2)]
        return offset_from_path_anchor(path, anchor_idx, self._sample_lateral(kind, width, safety))

    def _sample_lateral(self, kind, width, safety):
        min_abs_cfg = safety.get("min_abs_lateral_by_kind", {})
        min_abs = float(min_abs_cfg.get(kind, safety.get("min_abs_lateral", 0.0)))
        half_width = max(float(width) * 0.5, min_abs)
        sign = -1.0 if self.rng.random() < 0.5 else 1.0
        return sign * self.rng.uniform(min_abs, half_width)

    def _is_far_from_existing(self, loc, existing_actors, min_distance):
        for actor in existing_actors:
            other = actor.get("spawn_location")
            if other is None:
                continue
            if euclidean_distance(loc, other, xy_only=True) < min_distance:
                return False
        return True

    def _spawn_clearance_score(self, loc, existing_actors, robot_start):
        distances = [euclidean_distance(loc, robot_start, xy_only=True)]
        for actor in existing_actors:
            other = actor.get("spawn_location")
            if other is not None:
                distances.append(euclidean_distance(loc, other, xy_only=True))
        return float(min(distances)) if distances else 0.0

    def _send_nav_command(self, actor_name, goal, command):
        x, y, z = [float(v) for v in goal[:3]]
        res = self.api.client.request(f"vbp {actor_name} {command} {x} {y} {z}", -1)
        if self._is_bad_response(res):
            fallback = "nav_to_goal_bypath" if command == "nav_to_goal" else "nav_to_goal"
            fallback_res = self.api.client.request(f"vbp {actor_name} {fallback} {x} {y} {z}", -1)
            return {"primary": res, "fallback_command": fallback, "fallback": fallback_res}
        return {"primary": res}

    def _send_nav_random(self, actor_name):
        nav_cfg = self.config.get("dynamic_navigation", {})
        car_cfg = nav_cfg.get("car_nav_random", {})
        radius = float(car_cfg.get("radius", nav_cfg.get("goal_radius", [600.0, 2200.0])[1]))
        loop = str(car_cfg.get("loop", True)).lower()
        res = self.api.client.request(f"vbp {actor_name} nav_random {radius} {loop}", -1)
        return {"primary": res, "radius": radius, "loop": loop}

    def _is_bad_response(self, response):
        text = str(response).lower()
        return "error" in text or "fail" in text or "unknown" in text

    def _parse_vector_response(self, response):
        try:
            parsed = json.loads(response)
            if isinstance(parsed, dict):
                value = parsed.get("nav_goal", parsed.get("Nav_goal", parsed.get("goal", response)))
            else:
                value = response
        except Exception:
            value = response
        nums = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", str(value))]
        if len(nums) < 3:
            raise ValueError(f"Could not parse nav goal from response: {response!r}")
        return nums[:3]

    def _template(self, kind):
        if kind == "human":
            return self.base_env.agent_configs["player"]
        return self.base_env.agent_configs[kind]

    def _scale(self, kind, template):
        configured = self.config.get("dynamic_agents", {}).get(kind, {}).get("scale")
        scale = configured if configured is not None else template.get("scale", [1, 1, 1])
        return [float(v) for v in scale[:3]]

    def _asset_path(self, kind, idx):
        tpl = self._template(kind)
        paths = tpl["asset_path"]
        if not isinstance(paths, list):
            return paths
        if kind == "car":
            cycle = self.config["dynamic_agents"]["car"].get("asset_index_cycle", [0])
            return paths[int(cycle[idx % len(cycle)]) % len(paths)]
        return paths[idx % len(paths)]

    def _path_anchor_indices(self, path, min_dist, max_dist):
        indices = []
        acc = 0.0
        for idx in range(1, len(path)):
            acc += float(np.linalg.norm(np.asarray(path[idx])[:2] - np.asarray(path[idx - 1])[:2]))
            if min_dist <= acc <= max_dist:
                indices.append(idx)
        return indices
