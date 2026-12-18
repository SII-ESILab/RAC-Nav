<p align="center">
  <a href="https://rac-nav.github.io/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/wordmark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/wordmark-light.svg">
      <img src="docs/wordmark-light.svg" width="278" alt="RAC-Nav">
    </picture>
  </a>
</p>

<h3 align="center">Benchmarking and Improving Social Robot Navigation<br>in Dynamic Human Environments</h3>

<p align="center">
  Mengyang&nbsp;Li<sup>1,2*</sup> &nbsp; Shengmin&nbsp;Song<sup>3,2*</sup> &nbsp; Youquan&nbsp;Liu<sup>4,2</sup> &nbsp; Wenhui&nbsp;Wei<sup>5</sup><br>
  Alan&nbsp;Liang<sup>2</sup> &nbsp; Yu&nbsp;Yang<sup>6</sup> &nbsp; Runnan&nbsp;Chen<sup>2†</sup>&nbsp;&nbsp;&nbsp;Yuexin&nbsp;Ma<sup>1†</sup>
</p>

<p align="center">
  <sub>¹&nbsp;ShanghaiTech&nbsp;University</sub> &nbsp; <sub>²&nbsp;Shanghai&nbsp;Innovation&nbsp;Institute&nbsp;(ESI&nbsp;Lab)</sub> &nbsp; <sub>³&nbsp;Southeast&nbsp;University</sub><br>
  <sub>⁴&nbsp;Fudan&nbsp;University</sub> &nbsp; <sub>⁵&nbsp;University&nbsp;of&nbsp;Science&nbsp;and&nbsp;Technology&nbsp;of&nbsp;China</sub> &nbsp; <sub>⁶&nbsp;Zhejiang&nbsp;University</sub><br>
  <sub>* Equal contribution &nbsp;·&nbsp; † Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://rac-nav.github.io/"><img src="https://img.shields.io/badge/Project%20Page-333399.svg?logo=googlehome&amp;logoColor=79baff" height="22" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.28726"><img src="https://img.shields.io/badge/arXiv-2612.28726-b5212f.svg?logo=arxiv&amp;logoColor=white" height="22" alt="arXiv:2612.28726"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-b7890a.svg" height="22" alt="Code license: MIT"></a>
  <a href="https://huggingface.co/datasets/SII-ESILab/RAC-NavBench"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-624aff.svg?logo=huggingface" height="22" alt="Hugging Face Dataset"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Docs-Quick%20Start-21845d.svg" height="22" alt="Quick Start"></a>
</p>

<p align="center">
  <a href="https://rac-nav.github.io/"><img src="docs/scenes.webp" width="824" alt="A robot navigates a Tokyo sidewalk before the view expands to all 32 scenes."></a>
</p>

## Reach, Avoid, Comply

Can a robot **reach** its goal, **avoid** pedestrians and **comply** with spatial rules on the same journey?

**RAC-NavBench** pairs PointGoal and vision-and-language navigation (VLN) on 269 routes across 32 scenes. Each route runs under Static, Moderate and High crowd conditions, so you can compare policies on identical paths as pedestrian traffic changes.

**[RAC-Harness](docs/RAC_HARNESS.md)** runs policies in real time. An asynchronous waypoint buffer keeps the robot moving between predictions, while a 10 Hz predictive guard checks the planned path for potential collisions.

<p align="center">
  <img src="docs/teaser.webp" width="840" alt="RAC-Nav overview showing Reach, Avoid, and Comply challenges across crowd loads, execution clocks, and RAC-Harness gains.">
</p>

## Quick Start

| I want to… | Start here |
|---|---|
| Run an existing model | [25 baselines and setup guides](baselines/README.md) · iPlanner and LightNav-0 walkthroughs |
| Evaluate a custom policy | [PointGoal](docs/POINTGOAL.md) · [VLN](docs/VLN.md) |
| Connect a multimodal model | [OpenAI-compatible and Anthropic tool clients](docs/AGENTS_API.md) |
| Run RAC-Harness | [10 Hz guard, real-time clock and waypoint buffer](docs/RAC_HARNESS.md) |
| Set up UE | [UnrealZoo installation, cameras and controller](docs/UNREALZOO_SETUP.md) |

### Try a PointGoal Policy on CPU

Use Python 3.11 and run these commands from the repository root. The [example](examples/pointgoal.py) turns toward the goal and drives forward. It uses synthetic input for the interface check and needs no simulator or weights.

```sh
python -m pip install -e .
export PYTHONPATH="$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
python examples/pointgoal.py runs/sample.npz
rac-nav-eval check-policy --policy pointgoal:create \
  --sample-npz runs/sample.npz --output runs/check.json
```

Look for `"status": "passed"` in `runs/check.json`. This checks sensor conversion, action format and reproducible resets. To test your own policy, replace `pointgoal:create` with an importable `module:factory`. The factory receives `config` and `checkpoint`. Its policy implements `reset` and `act`. The default [policy interface](rac_harness/policy_sdk.py) provides RGB, depth in meters and the goal in robot-relative forward/left coordinates. Return linear speed in m/s and angular speed in rad/s, positive left.

## Get the Benchmark

Download [RAC-NavBench](https://huggingface.co/datasets/SII-ESILab/RAC-NavBench) into an empty directory with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). For an existing copy, point `RAC_DATA_ROOT` at the directory containing `manifest.json` and skip the download.

```sh
export RAC_DATA_ROOT="$PWD/data/RAC-NavBench-v1.0"
hf download SII-ESILab/RAC-NavBench --repo-type dataset --local-dir "$RAC_DATA_ROOT"
rac-navbench validate "$RAC_DATA_ROOT"
```

The full set has 807 environments and 1,614 tasks. The validator checks file digests, geometry and task pairing offline.

<p align="center">
  <img src="docs/overview.webp" width="840" alt="RAC-NavBench design and evaluation pipeline covering 32 indoor, outdoor and transitional scenes, paired PointGoal and VLN tasks, nested crowds, and Reach/Avoid/Comply metrics.">
</p>

## Run in UnrealZoo

Follow the [simulator setup](docs/UNREALZOO_SETUP.md). Start with the six static development routes using the example module above.

```sh
rac-nav-eval run --source-root "$RAC_DATA_ROOT/dev_city" \
  --policy pointgoal:create --method turn_and_go \
  --difficulty static --no-video --output-dir runs/city
```

Inspect per-episode scores in `runs/city/results.csv` and the completed run in `runs/city/eval_summary.json`. For the benchmark, use `--source-root "$RAC_DATA_ROOT"` with a fresh output directory and choose `static`, `dynamic_moderate`, `dynamic_high` or `all`. Keep development scores separate.

To check a single route, add `--map-id Storagehouse --episode-index 9 --difficulty static` with the full test root. The episode index is zero-based within the selected scene and crowd setting. Preview selection with `--dry-run`. A real run checks the package before launching UE, which can take several minutes on shared storage. Without an index, `rac-nav-eval run` selects **all** matching routes.

The same command accepts one of `--policy module:factory --method NAME`, `--agent-config FILE --method NAME` or `--native MODEL_KEY`. For example, after installing LightNav-0, run this single VLN episode with video.

```sh
rac-nav-eval run --source-root "$RAC_DATA_ROOT" --native lightnav-0 \
  --map-id Storagehouse --episode-index 9 --difficulty static \
  --video --record-every 3 --output-dir runs/lightnav
rac-nav-report runs/lightnav
```

## Review a Run

Run `rac-nav-report runs/city` and open `runs/city/report.html` locally. The report links to per-episode outcomes, the CSV and the JSON summary. Keep the directory together when moving it. Use `rac-nav-eval run --video` to capture a dashboard with the camera view, overhead scene, executed trail and any recorded trajectory predictions. Recording increases startup time. Use `--keep-captures` for frame-level debugging.

To run a trained model, use `rac-baseline list`, then [install the model and its checkpoint](baselines/README.md) and verify its paths with `rac-baseline check iplanner`. Simulator files, model code from upstream projects and checkpoints are installed separately. For browser-based human teleoperation, see `rac-nav-teleop --help`.

### Metrics

| Field | Interpretation |
|---|---|
| SR | Task completion, regardless of pedestrian contact |
| SafeSR | Task completion with no active pedestrian contact |
| Strict-SafeSR | Task completion with no pedestrian contact of any kind |
| RAC-SR@80 | SafeSR with DCR ≥ 0.80 |
| Ped. | Mean pedestrian contact events per crowd episode, including passive contacts (static episodes excluded) |
| RC | Best valid progress along the reference route, set to 1 on completion |
| SPL | Completion weighted by reference length divided by the larger of traveled and reference length |
| DCR | Fraction of traveled distance in compliant space, undefined at zero distance |
| Latency | Seconds from observation readiness to executable output, averaged per episode |

<details>
<summary>Programmatic JSON/CSV schema and evaluation-validity notes</summary>

- HTML and Markdown reports read `publication_metrics`. For programmatic use, read `overall.publication_metrics` in `eval_summary.json` or JSON-decode the `publication_metrics` cell in each CSV row. Latency is a sibling field and rates are fractions.
- The frozen v1.0 **top-level** `SR` equals **Strict-SafeSR**; use `publication_metrics.SR` for pure arrival. A stationary or rear-approach contact can be passive under the [onset rules](rac_harness/publication_metrics.py). Missing attribution is shown as unavailable when event counts disagree.
- PointGoal uses a 0.5 m horizontal threshold and 1 m height tolerance; VLN requires an explicit `STOP` within the task radius (passing a goal without stopping can give high RC and zero SR). See the [metric definitions](rac_harness/metrics.py) and [VLN completion rule](rac_harness/vln_arrival.py).
- Use `--max-steps 12` for a short integration check. Inspect `run_kind`, `expected`, `completed` and `overall.valid_n` before interpreting a score. Development and step-limited runs are excluded from formal comparisons. Keep detailed run logs local, as they can contain filesystem paths, observations and provider usage.

</details>

## Tests

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

## Citation

```bibtex
@misc{li2026racnav,
  title  = {{RAC-Nav}: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments},
  author = {Li, Mengyang and Song, Shengmin and Liu, Youquan and Wei, Wenhui and
            Liang, Alan and Yang, Yu and Chen, Runnan and Ma, Yuexin},
  year   = {2026},
  eprint = {2612.28726},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.28726}
}
```

## License & Acknowledgments

The RAC-Nav code is released under the [MIT License](LICENSE).

We thank the [UnrealZoo](https://github.com/UnrealZoo/unrealzoo-gym) team for the simulation environments and Python interface that make closed-loop evaluation in RAC-NavBench possible.
