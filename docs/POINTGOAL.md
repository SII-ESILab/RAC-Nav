# PointGoal · connect your own policy

Start from [the example](../examples/pointgoal.py). A factory accepts keyword arguments `config` (a JSON object) and `checkpoint` (a file path or null). Load your model once. Clear recurrent state, queues and random generators on every `reset(observation_spec, action_spec, *, seed)`. A worker can reuse one instance for several episodes.

For the default velocity interface, implement `act(observation)`. The evaluator passes read-only arrays. Keep preprocessing in the adapter.

| Field | Meaning |
|---|---|
| `rgb` | 360 × 640 × 3 RGB uint8 |
| `depth_m`, `depth_valid` | Optical-axis depth in meters and a validity mask |
| `intrinsic` | Camera matrix |
| `goal_forward_left_m` | Target in the current robot frame, forward and left in meters |
| `measured_ego_vw` | Measured linear and angular velocities |
| `sim_time_s`, `public_step` | Simulation time and control index |

Return `VelocityAction(linear_mps, angular_rps)`. A positive angular velocity turns left. Read velocity bounds from the action specification. The evaluator checks arrival and applies the episode budget. Do not read scene files, reference paths, pedestrian states or future observations in the policy.

## Check the interface without UE

From the checkout, with RAC-Nav installed, run the following in one shell.

```sh
export PYTHONPATH="$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
python examples/pointgoal.py runs/sample.npz
rac-nav-eval check-policy --policy pointgoal:create --sample-npz runs/sample.npz --output runs/check.json
```

The generated sample contains synthetic sensor-boundary inputs in BGR and centimeters. The policy receives converted RGB and meters. Repeating `--sample-npz` supplies a sequence. Verify `status` and `reset_sequence_reproducible` before opening the simulator.

## Run one episode

Complete [UnrealZoo setup](UNREALZOO_SETUP.md) first. Use a new output directory on each run.

```sh
rac-nav-eval run --source-root "$RAC_DATA_ROOT/dev_city" \
  --difficulty static --episode-index 0 --policy pointgoal:create --method turn_and_go \
  --output-dir runs/pointgoal-demo --no-video
rac-nav-report runs/pointgoal-demo
```

Replace `pointgoal:create` with your own importable factory. Supply `--policy-config path/to/config.json`, `--checkpoint path/to/weights.pt` and repeat `--policy-code` for additional source files as needed. Use `rac-nav-eval run` for full selected conditions.

Trajectory models use [TrajectoryAction](../rac_harness/policy_sdk.py) with a [TrajectoryPlan](../rac_harness/trajectory_plan.py). Declare `"trajectory_controller": "shared_mpc_v1"` in the policy JSON and select the same controller on the CLI. See [iPlanner and the native model process](../baselines/README.md) for an isolated model environment and dedicated camera.
