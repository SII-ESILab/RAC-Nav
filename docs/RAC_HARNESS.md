# RAC-Harness

Use the [standard setup](UNREALZOO_SETUP.md) including acados, then choose a trajectory experiment or a language agent. Both use the same 0.1 s control interval. The real-time modes charge model latency to simulation time. Engine frame pacing is a separate setting.

## Compare a trajectory policy with and without the guard

Use the [FLUX source revision and checkpoint](../baselines/README.md) under `$RAC_MODELS/pointgoal/FLUX`. This in-process controller imports FLUX from the evaluator interpreter. Install the upstream inference dependencies there, including CUDA PyTorch, torchvision, diffusers, imageio and Flask. For the guard, install Ultralytics and obtain [YOLO26n](https://github.com/ultralytics/assets/releases) separately. Keep its original filename. Run from an activated evaluator shell.

```sh
python -m pip install ultralytics==8.4.239
export RAC_MODELS="$HOME/rac-models"
export FLUX_CKPT="$RAC_MODELS/pointgoal/FLUX/checkpoints/flux_v1.ckpt"
export SOCIALNAV_PERSON_DETECTOR="$RAC_MODELS/yolo26n.pt"
test -s "$FLUX_CKPT" && test -s "$SOCIALNAV_PERSON_DETECTOR"
```

The following Bash commands use a single Moderate episode in the full benchmark. Start each run in a fresh directory.

```bash
route=(--source-root "$RAC_DATA_ROOT" --difficulty dynamic_moderate --map-id Storagehouse --episode-index 9)
policy=(--baseline flux --checkpoint "$FLUX_CKPT")
rac-nav-eval run "${route[@]}" "${policy[@]}" --dry-run --output-dir runs/flux
rac-nav-eval run "${route[@]}" "${policy[@]}" --output-dir runs/flux
rac-nav-eval run "${route[@]}" "${policy[@]}" --guard --output-dir runs/flux-guard
rac-nav-report runs/flux
rac-nav-report runs/flux-guard
```

Use `--baseline flux` for both runs so the cameras, trajectory proposals and shared MPC agree. The separate `--native` worker and velocity-only policies do not expose the ranked candidates required by this guard. NavDP, NavOL and X-NavDP can instead use `--baseline navdp|navol|x-navdp` with a running [compatible HTTP service](../rac_harness/navdp_http.py), `--server-port` and a matching checkpoint. The service must support the evaluator's reproducibility checks.

The guard uses front RGB-D, estimated person motion and the proposed trajectories. Inspect `rac_guard` events in each episode's `logs/adapter_trace.jsonl` for detections and decisions. The scorer separately measures contact against simulated pedestrians. A detector miss does not exempt a contact.

## Run an asynchronous multimodal agent

Choose an endpoint and key as described in [the provider guide](AGENTS_API.md). The model must support vision and tool calls. The checkpoint and detector variables above stay in the evaluator shell. A provider run sends observations to the chosen endpoint and may incur charges.

```bash
python examples/configure_agent.py --task vln --provider openai --model YOUR_MODEL_ID \
  --execution realtime_async_guard --output runs/async-guard.json
rac-nav-eval run "${route[@]}" --agent-config runs/async-guard.json --method my_vln \
  --trajectory-controller shared_mpc_v1 --checkpoint "$FLUX_CKPT" --output-dir runs/async-guard
rac-nav-report runs/async-guard
```

Use a fresh JSON and output folder for each comparison. The helper also supports `--task pointgoal` and `--provider anthropic`.

| Execution | During model inference | Guard |
|---|---|---|
| `paused` | Simulation pauses | Off |
| `paused_async_guard` | Simulation pauses | On |
| `realtime_sync` | World advances, robot holds | Off |
| `realtime_async` | World advances, robot follows authorized waypoints | Off |
| `realtime_async_guard` | Same buffer with a check at every control tick | On |

The `point` tool accepts up to three ordered [forward, left] waypoints in meters or a pixel from the latest front observation. For example, `{"waypoints":[[1,0],[2,0.4]],"mode":"replace"}` replaces the route. Use `append` to refill it. The buffer holds one current segment and up to two pending segments. When it runs out, the robot holds. A VLN agent must explicitly issue STOP.

Inspect `logs/control_cycle.jsonl` for guard state, hold reasons and simulation time. The [timing code](../rac_harness/agent_timing.py) accounts for overlapping model calls and excludes failed network attempts. See [the score definitions](../README.md#read-the-scores) for SR, SafeSR and Strict-SafeSR.
