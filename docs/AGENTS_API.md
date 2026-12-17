# Multimodal navigation with tool calls

The direct provider agent uses either OpenAI Chat Completions or Anthropic Messages. It needs a vision model with tool calling, Chromium for the executed odometry view and credentials for the selected endpoint. Every episode starts a separate conversation. The provider receives sensor images, the task prompt and tool responses. Calls can incur charges.

## Configure one endpoint

Use the same activated Python environment as the evaluator. Set the API key in your environment or secret manager. Keep it out of JSON, shell history and published run logs. Substitute your actual model ID.

```sh
export SOCIALNAV_ODOMETRY_BROWSER="$(command -v chromium)"
python examples/configure_agent.py --task vln --provider openai \
  --model YOUR_MODEL_ID --output runs/provider.json
```

| Provider flag | Key variable | Optional base URL | Path added by the client |
|---|---|---|---|
| `openai` | `OPENAI_API_KEY` | `OPENAI_BASE_URL` | `/chat/completions` |
| `anthropic` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` | `/messages` |

Use a base URL ending in `/v1` when the server expects that prefix. OpenAI-compatible servers must support `tools`, `parallel_tool_calls=false`, `max_completion_tokens` and image URLs embedded as data. For a local service, verify that the endpoint and credentials belong together. For Anthropic, generate a new file with `--provider anthropic`. Set `--task pointgoal` to use a goal vector.

## Test one episode

```sh
rac-nav-eval run --agent-config runs/provider.json \
  --method my_agent --source-root "$RAC_DATA_ROOT/dev_city" --difficulty static \
  --episode-index 0 \
  --no-video --output-dir runs/provider-city
```

The agent reads the prompt, calls `observe`, then sends `step` with up to five [actions](VLN.md). PointGoal additionally exposes `getpointgoal`. For VLN, STOP must come from the model. Text alone does not execute motion. The local navigation bridge exposes only the selected task's tools.

Inspect `logs/agent_session/tools.json`, `logs/agent_session/agent_stderr.log` and `logs/agent_session/provider_requests.jsonl` in the episode directory. The last file records completed provider responses and returned usage. Missing usage is unknown. Keep these logs private.

The provider adapters can be tested locally with `python -m pytest tests/test_public_baselines.py -k provider`. These tests use simulated responses and exercise image and tool-call serialization without making API requests.
