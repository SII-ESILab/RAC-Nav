import json
from types import SimpleNamespace
import pytest
import numpy as np
from rac_harness.metric_contract import EvaluatedController, AlgorithmFailure
from rac_harness.episode_metrics import compute_metrics
from tests.test_seven_metrics import episode
from rac_harness.simulation.envs.episode_loop import run_episode

class Recorder:
    def __init__(self, root):
        (root / "logs").mkdir()
        self.path = root / "logs" / "step_data.jsonl"
        self.rows = []
        self.events = []
    def log_event(self, *args):
        self.events.append(args[0])
    def record_step_metadata(self, step, row, **kwargs):
        self.rows.append(row)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row)+"\n")

class Sim:
    def __init__(self, poses):
        self.poses, self.i = poses, 0
    def get_robot_pose(self):
        return self.poses[self.i]+[0, 0, 0]
    def step_with_dynamic_clock(self, action, clock, duration):
        self.i += 1
        return None, 0, False, {"Pose": [self.get_robot_pose()]}

class Spawner:
    actors = []
    def __init__(self, sim):
        self.sim = sim
        self._runtime_clock = SimpleNamespace(consolidated_readback_enabled=False, sample=lambda: {"timestamp_s": sim.i*.1},
                                              wait_for_policy=lambda *args: None)
    def snapshot_states_incremental(self, *args):
        # Contact only in the middle of the chunk, including a stationary human.
        pose = [400, 0, 100] if self.sim.i == 2 else [9999, 0, 100]
        return [{"type": "human", "id": "h", "pose": pose, "present": True}], True
    def annotate_activity_states(self, step, states):
        return states
    def update_navigation(self, *args, **kwargs):
        return []

class Controller:
    def start(self): pass
    def stop(self): pass
    def should_quit(self): return False
    def should_reset(self): return False
    def get_action(self, obs): return ((0, 50), 0, 0)

class RecordingController(Controller):
    wants_rgb_context = True
    def __init__(self):
        self.context_steps = []
    def update_context(self, depth, pose, agents, step, *, rgb_bgr=None):
        assert depth is not None and rgb_bgr is not None
        self.context_steps.append(step)

class CaptureCamera:
    def __init__(self):
        self.multiview_steps = []
        self.policy_steps = []
        self.step = -1
    def capture_synchronized_multiview(self, **kwargs):
        self.multiview_steps.append(self.step)
        return {"depth_raw": "depth", "first_rgb": "rgb",
                "capture_source": "synchronized_get_img_batch"}
    def capture_synchronized_policy_rgbd(self):
        self.policy_steps.append(self.step)
        return {"depth_raw": "depth", "first_rgb": "rgb",
                "capture_source": "synchronized_policy_rgbd_get_img_batch"}

class SamplingRecorder(Recorder):
    def __init__(self, root):
        super().__init__(root)
        self.depth_steps = []
        self.multiview_steps = []
    def record_depth(self, step, *args, **kwargs):
        self.depth_steps.append(step)
    def record_multiview(self, step, capture):
        self.multiview_steps.append(step)


def test_no_video_reuses_policy_depth_for_sparse_recording(tmp_path):
    sim = Sim([[i * 10, 0, 100] for i in range(8)])
    sim.base_env = SimpleNamespace(tracker_id=0)
    original_step = sim.step_with_dynamic_clock
    def step(action, clock, duration):
        _, reward, done, info = original_step(action, clock, duration)
        return [np.zeros((360, 640, 3), np.uint8)], reward, done, info
    sim.step_with_dynamic_clock = step
    depths, saved, received = [], [], []
    camera = SimpleNamespace(capture_depth=lambda: depths.append(f"depth_{len(depths)}") or depths[-1])
    recorder = SamplingRecorder(tmp_path)
    recorder.record_depth = lambda step, depth, *args, **kwargs: saved.append(depth)
    controller = RecordingController()
    controller.update_context = lambda depth, *args, **kwargs: received.append(depth)
    config = {"episode": {"max_steps": 7, "success_distance": 1},
              "dynamic_navigation": {"clock_policy": "ue_motion_windows_v1"},
              "recording": {"save_depth_npy": True}, "sensors": {"synchronized_multiview": False}}
    status = run_episode.__wrapped__(sim, config, controller, camera, Spawner(sim), [],
        {"episode_id": "depth_reuse", "goal": [1000, 0, 100]}, recorder,
        SimpleNamespace(enabled=False), record_every=5)
    assert status == "max_steps"
    assert len(depths) == 7
    assert saved == [received[0], received[5]]

def run(tmp_path, poses, factory=Controller):
    sim = Sim(poses)
    sim.base_env = SimpleNamespace(tracker_id=0)
    recorder = Recorder(tmp_path)
    config = {"episode": {"max_steps": len(poses)-1, "success_distance": 50},
              "dynamic_navigation": {"clock_policy": "ue_motion_windows_v1"},
              "recording": {"save_depth_npy": False}, "sensors": {}}
    ep = episode(goal=(600, 0, 100))
    ep.update(schema_version="racnav_social_activity_episode_v2",
              dynamic_agents=[{"type": "human", "id": "h", "activity": {"protocol_version": 2}}])
    status = run_episode.__wrapped__(sim, config, EvaluatedController(factory), None,
        Spawner(sim), [], {"episode_id": "a", "goal": ep["robot"]["goal"]}, recorder,
        SimpleNamespace(enabled=False))
    from tests.test_occupancy_compliance import wide_indoor_asset
    return compute_metrics(ep, status, status, tmp_path, 1, len(poses)-1,
                           social_occupancy_root=wide_indoor_asset(tmp_path / "occupancy")), recorder

def test_online_does_not_stop_wrong_floor_and_samples_entire_chunk(tmp_path):
    row, recorder = run(tmp_path, [[0, 0, 100], [600, 0, 350], [400, 0, 100], [600, 0, 100]])
    assert len(recorder.rows) == 4
    assert row["steps"] == 3 and row["NCT"] == 1
    assert row["SR"] == row["HCR"] == 1
    assert row["success_contract_consistent"]

def test_sparse_presentation_keeps_policy_rgbd_on_each_control_step(tmp_path):
    poses = [[0, 0, 100], [100, 0, 100], [200, 0, 100], [300, 0, 100],
             [400, 0, 100], [500, 0, 100], [550, 0, 100], [560, 0, 100]]
    sim = Sim(poses)
    sim.base_env = SimpleNamespace(tracker_id=0)
    camera = CaptureCamera()
    def step_sim(_action, _clock, _duration):
        camera.step = sim.i
        sim.i += 1
        return None, 0, False, {"Pose": [sim.get_robot_pose()]}
    sim.step_with_dynamic_clock = step_sim
    recorder = SamplingRecorder(tmp_path)
    config = {"episode": {"max_steps": 7, "success_distance": 1},
              "dynamic_navigation": {"clock_policy": "ue_motion_windows_v1"},
              "recording": {"save_depth_npy": True},
              "sensors": {"synchronized_multiview": True}}
    status = run_episode.__wrapped__(sim, config, EvaluatedController(RecordingController),
        camera, Spawner(sim), [], {"episode_id": "sampled", "goal": [1000, 0, 100]},
        recorder, SimpleNamespace(enabled=False), record_every=5)
    assert status == "max_steps"
    assert camera.multiview_steps == [0, 5]
    assert camera.policy_steps == [1, 2, 3, 4, 6]
    assert recorder.depth_steps == recorder.multiview_steps == [0, 5]
    assert recorder.multiview_steps == [0, 5]

def test_unpaced_tick_is_enabled_only_after_native_tick_calibration(tmp_path):
    sim = Sim([[0, 0, 100], [100, 0, 100]])
    sim.base_env = SimpleNamespace(tracker_id=0)
    recorder = Recorder(tmp_path)
    spawner = Spawner(sim)
    enabled_at = []
    spawner._runtime_clock.enable_unpaced_fixed_tick = lambda: (
        enabled_at.append(sim.i) or {"policy": "test", "native_tick_dt_s": 1 / 30}
    )
    config = {"episode": {"max_steps": 1, "success_distance": 1},
              "dynamic_navigation": {"clock_policy": "ue_motion_windows_v1"},
              "recording": {"save_depth_npy": False}, "sensors": {}}
    status = run_episode.__wrapped__(sim, config, EvaluatedController(Controller), None,
        spawner, [], {"episode_id": "paced", "goal": [1000, 0, 100]}, recorder,
        SimpleNamespace(enabled=False), unpaced_fixed_tick=True)
    assert status == "max_steps"
    assert enabled_at == [1]
    assert any(event.get("event") == "runtime_pacing_enabled" for event in recorder.events)

def test_context_failure_retains_just_executed_sample(tmp_path):
    class Failing(Controller):
        supports_sensorless_context_update = True
        def update_context(self, *args, **kwargs):
            raise RuntimeError("planner broke")
    with pytest.raises(AlgorithmFailure, match="planner broke"):
        run(tmp_path, [[0, 0, 100], [200, 0, 100]], Failing)
    rows = [json.loads(line) for line in (tmp_path / "logs" / "step_data.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[-1]["public_step"] == 1

def test_start_failure_still_has_initial_sample(tmp_path):
    class Failing(Controller):
        def start(self): raise RuntimeError("model initialization failed")
    with pytest.raises(AlgorithmFailure):
        run(tmp_path, [[0, 0, 100], [200, 0, 100]], Failing)
    rows = [json.loads(line) for line in (tmp_path / "logs" / "step_data.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["sample_kind"] == "initial"
