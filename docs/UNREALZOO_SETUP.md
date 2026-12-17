# UnrealZoo setup

Use Linux UnrealZoo UE5.7 **3.1.1**, UnrealCV **1.3.2**, and the official Gym `v3.1` source. Download and extract the Linux build. Set `UnrealEnv` to the directory containing the extracted package and `RAC_UNREALZOO_PACKAGE` to the UE package itself for teleoperation. [Official UnrealZoo releases](https://huggingface.co/datasets/UnrealZoo/UnrealZoo_UE5/tree/main) · [Official ModelScope mirror](https://modelscope.cn/datasets/UnrealZoo/UnrealZoo-UE5/files)

The compatibility patch supports isolated UnrealCV ports, startup camera registration and capture, and explicit batches for the 10 Hz evaluation clock. Apply it to the matching official Gym revision.

```sh
git clone --branch v3.1 https://github.com/UnrealZoo/unrealzoo-gym.git
git -C unrealzoo-gym checkout 47338582754b51b605cd2aa1cd5171d2316b5d2c
git -C unrealzoo-gym apply /path/to/RAC-Nav/third_party/unrealzoo-runtime.patch
python -m pip install -e ./unrealzoo-gym
```

Set `RAC_DATA_ROOT` to the extracted RAC-NavBench package. Supply an output directory for each run. The runner reads `configs/scene_doors.json`, `configs/scene_runtime.json` and `configs/map_rgb_profiles.json` from the selected package. Preserve UE level IDs and apply the packaged door exceptions after loading a scene. The default evaluation body is the stable Go2 capsule. G1 and the wheeled profiles use their own camera calibration and geometry.

Use a free loopback port and an isolated simulator output directory. Browser teleoperation on Linux uses `gcc` for its local port shim, `nvidia-smi` and `vulkaninfo` for GPU selection. The CPU dataset validation command requires no UnrealZoo installation.

Install the simulation dependencies from the RAC-Nav checkout and select the 3.1.1 executable explicitly. The pinned Gym Track settings may otherwise select a 3.0 binary. Adjust the extraction directory below for your machine.

```sh
python -m pip install -e '.[simulation]'
export UnrealEnv="$HOME/UnrealEnv"
export RAC_UNREALZOO_PACKAGE="$UnrealEnv/UnrealZoo_UE5_7_Linux_v3.1.1"
export GYM_UNREALCV_BINARY_OVERRIDE="$RAC_UNREALZOO_PACKAGE/Linux/UnrealZoo_UE5_7/Binaries/Linux/UnrealZoo_UE5_7"
test -x "$GYM_UNREALCV_BINARY_OVERRIDE"
```

With the example module on PYTHONPATH, check the six City routes before starting the simulator.

```sh
python -m rac_harness.baseline_eval --policy pointgoal:create --method turn_and_go \
  --source-root "$RAC_DATA_ROOT/dev_city" --difficulty static --all-episodes --dry-run
```

## Trajectory control and replay

For models using shared MPC, build [acados](https://github.com/acados/acados) with its submodules and qpOASES enabled. Install a C compiler, CMake and Make first. Run these commands in the evaluator environment.

```sh
export ACADOS_SOURCE_DIR="$HOME/acados"
git clone --recurse-submodules https://github.com/acados/acados.git "$ACADOS_SOURCE_DIR"
cmake -S "$ACADOS_SOURCE_DIR" -B "$ACADOS_SOURCE_DIR/build" -DACADOS_WITH_QPOASES=ON -DCMAKE_INSTALL_PREFIX="$ACADOS_SOURCE_DIR"
cmake --build "$ACADOS_SOURCE_DIR/build" --target install -j4
python -m pip install -e "$ACADOS_SOURCE_DIR/interfaces/acados_template" casadi==3.7.2
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import casadi, acados_template'
```

Install the matching acados template renderer at `$ACADOS_SOURCE_DIR/bin/t_renderer` and check that it is executable. Keep the exported paths in the evaluator shell. The solver generates and compiles code on first use. For video, add FFmpeg with libx264 to PATH. Use `--no-video` for the first sensor and control check.
