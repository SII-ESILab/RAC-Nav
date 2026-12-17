# VLN · connect an instruction-following agent

For a released model with its own camera and controller, follow the [LightNav-0 example](../baselines/README.md). For a custom discrete-action agent, use [examples/vln.py](../examples/vln.py) and [configs/vln.example.json](../configs/vln.example.json).

## Run a minimal client

Complete [UnrealZoo setup](UNREALZOO_SETUP.md) and run from the checkout.

```sh
export PYTHONPATH="$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
rac-nav-eval run --source-root "$RAC_DATA_ROOT/dev_city" \
  --difficulty static --episode-index 0 --agent-config configs/vln.example.json \
  --method example-vln \
  --output-dir runs/vln-demo --no-video
rac-nav-report runs/vln-demo
```

The example deliberately moves once, observes again and sends STOP. It tests integration. An early STOP away from the target is a failed navigation attempt.

## Replace the example model

1. Create one model per episode using the full English instruction from `SOCIALNAV_AGENT_INSTRUCTION`. The agent receives a briefing on stdin. Read it before requesting a frame.
2. Replace `ExampleModel.act` with your inference call. The example decodes the front RGB view as a PIL image. Maintain history inside the process. The `custom_vln` configuration uses direct actions without an odometry image or PointGoal coordinates.
3. Call `observe` before each `step`. Return one to five integer actions in a list. A batch runs in order without another image. STOP must be last.
4. Update the model name and command in your own JSON. The agent starts in an empty temporary working directory. Use an absolute interpreter and script path or an installed module. Point to weights by absolute path. Reuse the evaluator's Python environment for the demo, or install the package in your own environment.

| ID | Command |
|---|---|
| 0 | STOP and end the attempt |
| 1 | Move forward 0.25 m |
| 2 | Turn left 15 degrees |
| 3 | Turn right 15 degrees |
| 4 | Wait 0.5 simulation seconds |

The scorer checks explicit STOP and distance to the fixed instruction endpoint. Inspect `vln_completion` in `results.csv` and the episode's `logs/agent_session/agent_stderr.log` if the agent exited early. API-based models use the separate [provider interface](AGENTS_API.md).
