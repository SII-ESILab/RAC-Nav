# Evaluate a released navigation model

Use the standard simulator and scorer with a model-specific camera profile and an isolated model process. Model sources, weights, Python environments and caches live outside the evaluation repository.

## Select a model

After [installing RAC-Nav and UnrealZoo](../docs/UNREALZOO_SETUP.md), choose a key from the catalog below. Paths are relative to `RAC_MODELS`. Set this to an absolute path.

```sh
export RAC_MODELS="$HOME/rac-models"
rac-baseline list
rac-baseline check iplanner
```

The check reports missing files, the upstream source revision, checkpoint location, Python version and selected package versions observed during evaluation. It checks paths only. Match the model's CUDA build to your driver. The [registry](registry.json) records a reference configuration, not a complete dependency lock.

## PointGoal example · iPlanner

In a fresh directory, clone the listed revision and create an independent model environment. Use the upstream installation instructions for native packages. The following example assumes a CUDA-compatible PyTorch installation in the new environment.

```sh
export MODEL="$RAC_MODELS/pointgoal/iPlanner"
git clone https://github.com/leggedrobotics/iPlanner.git "$MODEL"
git -C "$MODEL" checkout 4a8d823ff9d09c3f626b727e7e00484b38f80d49
python3.12 -m venv "$MODEL/.venv"
"$MODEL/.venv/bin/python" -m pip install torch torchvision pypose==0.7.3 numpy scipy opencv-python-headless Pillow
mkdir -p "$MODEL/.weights"
```

Save the [author-provided checkpoint](https://drive.google.com/file/d/1UD11sSlOZlZhzij2gG_OmxbBN4WxVsO_/view) as `$MODEL/.weights/plannernet.pt`. This model loads a serialized network object. Only use trusted files. Install the [MPC dependencies](../docs/UNREALZOO_SETUP.md) in the evaluator environment.

```sh
rac-baseline check iplanner
rac-nav-eval run --native iplanner --source-root "$RAC_DATA_ROOT/dev_city" --difficulty static \
  --episode-index 0 --output-dir runs/iplanner-city
rac-nav-report runs/iplanner-city
```

## VLN example · LightNav-0

Clone the revision in the registry and install its Hugging Face inference dependencies in Python 3.11. The evaluator interpreter remains active in your shell.

```sh
export MODEL="$RAC_MODELS/vln/LightNav-0"
git clone https://github.com/lightorigins/LightNav-0.git "$MODEL"
git -C "$MODEL" checkout 3015508b70fb6e30bbd66701e94c9b916dcb8df8
python3.11 -m venv "$MODEL/.venv"
"$MODEL/.venv/bin/python" -m pip install -e "$MODEL"
hf download LightOriginsHQ/LightNav-0 --local-dir "$MODEL/.weights"
rac-baseline check lightnav-0
rac-nav-eval run --native lightnav-0 --source-root "$RAC_DATA_ROOT/dev_city" --difficulty static \
  --episode-index 0 --output-dir runs/lightnav-city
rac-nav-report runs/lightnav-city
```

The native VLN process receives the instruction and its declared sensor inputs. Arrival requires an explicit STOP inside the task radius. For a custom agent see [VLN](../docs/VLN.md). For chat APIs see [multimodal agents](../docs/AGENTS_API.md).

## Evaluation options

- Select one map with `--map-id`. Add `--episode-index 0` for the first episode per scene and difficulty. Select one difficulty and one scene for a single run. Add `--dry-run` to print the selection before launching UE.
- Omit `--episode-index` for every route in the selected maps and crowd settings. Omit `/dev_city` for the test package. Use distinct output folders for different runs.
- `--max-steps N` limits an integration check. Do not compare a shortened run with the full episode budget.
- Add `--video` to enable replay rendering. `--keep-captures` retains synchronized images. Video runs need FFmpeg with H.264 support.
- The method camera and the presentation camera can have different geometry. Inspect the per-episode `logs/native_camera.json` and `logs/native_model.log` for capture and inference diagnostics.

## Model catalog

The source links identify the upstream code. Keep each project at the indicated location and install its environment as `.venv` inside that project. Download only models you are authorized to use. Some projects require additional assets or access from the authors.

### PointGoal

| Key | Source directory | Checkpoint under source | Output |
|---|---|---|---|
| `iplanner` | [pointgoal/iPlanner](https://github.com/leggedrobotics/iPlanner/tree/4a8d823ff9d09c3f626b727e7e00484b38f80d49) | [`.weights/plannernet.pt`](https://drive.google.com/file/d/1UD11sSlOZlZhzij2gG_OmxbBN4WxVsO_/view) | trajectory |
| `viplanner` | [pointgoal/ViPlanner](https://github.com/leggedrobotics/viplanner/tree/6fcf3c60f6fa3b28b3a11af054d6033825923789) | [`.weights/model.pt`](https://drive.google.com/file/d/1PY7XBkyIGESjdh1cMSiJgwwaIT0WaxIc/view) | trajectory |
| `falcon` | [pointgoal/Falcon](https://github.com/Zeying-Gong/Falcon/tree/d15ef512c4b1451f9daeaf6d4d7ecc702ed57430) | [`.weights/pretrained_model/falcon_noaux_25.pth`](https://drive.google.com/drive/folders/1Bx1L9U345P_9pUfADk3Tnj7uK01EpxZY) | velocity |
| `socialnav-map` | [pointgoal/SocialNav-Map](https://github.com/linglingxiansen/SocialNav-Map/tree/da997b2c21fb6dd08f996104bcad07a46c084290) | [Detector](https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth) | velocity |
| `citywalker` | [pointgoal/CityWalker](https://github.com/ai4ce/CityWalker/tree/ab0ef60b17dc4d1d16c7d95dd143e6dac91abed1) | [`.weights/CityWalker_2000hr.ckpt`](https://github.com/ai4ce/CityWalker/releases) | trajectory |
| `limo` | [pointgoal/LiMo](https://github.com/leggedrobotics/less-is-more/tree/b315fd67c1c731fd889dd1fc1ea8e493b0212ff3) | [`.weights/limo_trained_on_D_aug.safetensors`](https://huggingface.co/yv1es/less-is-more) | SE2_trajectory |
| `logoplanner` | [pointgoal/LoGoPlanner](https://github.com/InternRobotics/NavDP/tree/bff5eb8857f50e082243fb455d312409daabc3aa) | [`.weights/logoplanner_policy.ckpt`](https://huggingface.co/InternRobotics/LoGoPlanner) | trajectory |
| `navdp` | [pointgoal/NavDP](https://github.com/InternRobotics/NavDP/tree/bff5eb8857f50e082243fb455d312409daabc3aa) | [`.weights/NavDP`](https://docs.google.com/forms/d/e/1FAIpQLSdl3RvajO5AohwWZL5C0yM-gkSqrNaLGp1OzN9oF24oNLfikw/viewform) | trajectory |
| `navol` | [pointgoal/NavOL](https://github.com/LogosIntelligenceLab/NavOL/tree/c0f3e8bb813f7910ac89c626d097136e3c89ad00) | [`.weights/models/checkpoints/navol-mpc-iter1000.pt`](https://huggingface.co/datasets/WAboutme/NavOL) | trajectory |
| `x-navdp` | [pointgoal/X-NavDP](https://github.com/InternRobotics/NavDP/tree/bff5eb8857f50e082243fb455d312409daabc3aa) | [`.weights/X-NavDP`](https://huggingface.co/InternRobotics/X-NavDP/blob/main/x-navdp_posttrain.ckpt) | trajectory |
| `socialnav` | [pointgoal/SocialNav](https://github.com/AMAP-EAI/SocialNav/tree/b958f0683521a024d14d183593750bddac7f75b5) | [`.weights`](https://huggingface.co/zjuSekineko/SocialNav-Qwen2.5-VL-SAFE-GRPO) | trajectory |
| `flowpilot-dst` | [pointgoal/FlowPilot-DST](https://github.com/VAIL-UCLA/FlowPilot/tree/b2085801f34eb55c66f141ecbc46f93483aa172e) | [`.weights`](https://huggingface.co/UCLA-VAIL/Visual-Navigation-Model-Checkpoints) | trajectory_and_velocity |
| `flux` | [pointgoal/FLUX](https://github.com/Zeying-Gong/FLUX/tree/21898204e68d97e06dadfc391acba3effd12847d) | [`checkpoints/flux_v1.ckpt`](https://huggingface.co/zgong313/FLUX) | trajectory |

### VLN

| Key | Source directory | Checkpoint under source | Output |
|---|---|---|---|
| `navid` | [vln/NaVid](https://github.com/jzhzhang/NaVid-VLN-CE/tree/ce2f804a43fb23f1d52431ec24be1acf74c3f4f4) | [`.weights/navid-7b-full-224-video-fps-1-grid-2-r2r-rxr-training-split`](https://huggingface.co/Jzzhang/NaVid) | discrete_action |
| `uni-navid` | [vln/Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid/tree/79ef5ea3fea14c205342d1ab070563d84c7a966a) | [`.weights/uninavid-7b-full-224-video-fps-1-grid-2`](https://huggingface.co/Jzzhang/Uni-NaVid) | action_chunk |
| `navila` | [vln/NaVILA](https://github.com/AnjieCheng/NaVILA/tree/76b98f233dd0fff05dfcd69435eec6740febff9d) | [`.weights`](https://huggingface.co/a8cheng/navila-llama3-8b-8f) | language_motion_command |
| `streamvln` | [vln/StreamVLN](https://github.com/InternRobotics/StreamVLN/tree/e48f6ff7e9201d93aae003e8f64b04c00cec13bc) | [`.weights`](https://huggingface.co/mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln_v1_3) | action_chunk |
| `internvla-n1` | [vln/InternVLA-N1](https://github.com/InternRobotics/InternNav/tree/7a5c62400ac45b313d9b709c740b64191556a242) | [`.weights`](https://huggingface.co/InternRobotics/InternVLA-N1) | trajectory |
| `dualvln` | [vln/DualVLN](https://github.com/InternRobotics/InternNav/tree/7a5c62400ac45b313d9b709c740b64191556a242) | [`.weights`](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN) | trajectory |
| `lightnav-0` | [vln/LightNav-0](https://github.com/lightorigins/LightNav-0/tree/3015508b70fb6e30bbd66701e94c9b916dcb8df8) | [`.weights`](https://huggingface.co/LightOriginsHQ/LightNav-0) | SE2_waypoints |
| `navgpt-vla` | [vln/NavGPT-VLA](https://github.com/metacognitionai/NavGPT-3/tree/f71232985b8a2edd2e2b57cc751f679c2f2b51b7) | [`.weights`](https://huggingface.co/Metacognition-AI/NavGPT3-8B) | trajectory |
| `navida` | [vln/NaVIDA](https://github.com/waynechu1021/NAVIDA/tree/b86316a78a2865c80b445ed5a8fcc08fc0243dfb) | [`.weights`](https://huggingface.co/waynechu/NaVIDA) | action_chunk |
| `awarevln` | [vln/AwareVLN](https://github.com/GWxuan/AwareVLN/tree/8f14eb8450cdd14ff4e3ba1ea04824255121e6be) | [`.weights/awarevln`](https://huggingface.co/gwx22/AwareVLN-ck) | reasoning_and_action |
| `janusvln` | [vln/JanusVLN](https://github.com/MIV-XJTU/JanusVLN/tree/8cfe3129f7af4ca276bd5e38f1fae7e5367a09ec) | [`.weights`](https://huggingface.co/misstl/JanusVLN_Extra) | action_chunk |
| `omninav` | [vln/OmniNav](https://github.com/amap-cvlab/OmniNav/tree/e8b485953c6555e841a3283c3e3a4f7d8d0f24c3) | [`.weights`](https://huggingface.co/chongchongjj/OmniNav_Flow) | continuous_waypoints |

## Additional assets and local changes

Use the catalog's pinned revision before applying any patch. The [worker](native/native_worker.py) runs in the model environment. Our camera conversion, physical control, action parsing and model-specific loading code live in [native](native/). Keep the upstream source tree separate. Check the upstream terms for each model and its weights.

- **AwareVLN** · From this checkout run `git -C "$RAC_MODELS/vln/AwareVLN" apply "$PWD/baselines/patches/awarevln.patch"` to register legacy checkpoint configuration names.
- **ViPlanner** · Place the matching training `model.yaml` beside `model.pt`. Under the project's `deployment/`, install the Mask2Former weights as `mask2former/model.pth`, the MMDetection config as `mask2former/mask2former_r50_coco.py` and its bases `_base_/datasets/coco_panoptic.py` and `_base_/default_runtime.py`.
- **SocialNav-Map** · Save the linked detector under `.weights/` using the original filename. Provide the [MapNav helper](https://github.com/linglingxiansen/MapNav/blob/4a3acc70270688630b4ca8f6df39f26585898e0d/huatu3.py) as `huatu3.py` in `deployment/vendor/` with an importable `cv_utils` package. Detection uses RGB-D and odometry.
- **NavOL** · Download both the policy and `.weights/models/navdp-cross-modal.ckpt` from the model distribution. The adapter initializes the backbone before restoring the policy.
- **FLUX** · The benchmark integration is provided in [flux_backend.py](native/flux_backend.py). Use the upstream model environment and weights in the catalog.

For StreamVLN download the first two assets below. For InternVLA-N1 download the depth model. Run the commands in an environment with the Hugging Face CLI installed.

```sh
shared="$RAC_MODELS/_shared/weights"
hf download google/siglip-so400m-patch14-384 --local-dir "$shared/siglip-so400m-patch14-384"
hf download Qwen/Qwen2.5-7B-Instruct tokenizer.json tokenizer_config.json vocab.json merges.txt --local-dir "$shared/streamvln-tokenizer"
hf download depth-anything/Depth-Anything-V2-Metric-Hypersim-Small depth_anything_v2_metric_hypersim_vits.pth --local-dir "$shared/depth-anything-v2-small"
```
