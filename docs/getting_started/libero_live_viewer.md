# Watch a LIBERO episode live

The MuJoCo desktop window follows the current LIBERO episode from the external camera. It updates after each simulator control step while the robot moves. The scene stays still while the harness waits for the model.

**GPU used** — NVIDIA RTX PRO 5000 72GB Blackwell, device `0`.

## Virtual environments

| Environment | Python | Interpreter | Use |
| --- | --- | --- | --- |
| vLLM server | 3.12 | `/home/teleop-rw8/Projects/fast-rua-work/envs/server/bin/python` | Serves the model and runs the evaluation harness |
| SAM3 | 3.12 | `/home/teleop-rw8/Projects/fast-rua-work/envs/sam3/bin/python` | Runs the segmentation service |
| LIBERO | 3.11 | `/home/teleop-rw8/Projects/Fast-RUA/harness/.venvs/bench-libero/bin/python` | Runs the simulator and the MuJoCo viewer |

The LIBERO setup generates `harness/.bench-data/libero-pro/env.sh` with the simulator runtime configuration. [Simulator setup](installation.md#4-standalone-3d-harness-benchmark-environments-harnessscriptssetup)

## Terminal 1 · Start vLLM

Keep this terminal running. The launcher serves `Fast-RUA-27B-RL` as `fast-rua-qwen27b` on port `18080`. Use a 16,384-token context for this LIBERO task. The CUDA toolkit and Ninja come from the server environment. [Server installation and checkpoint download](local_inference.md)

```bash
cd /home/teleop-rw8/Projects/Fast-RUA
WORK_DIR=/home/teleop-rw8/Projects/fast-rua-work
SERVER_ENV="$WORK_DIR/envs/server"
SERVER_PYTHON="$SERVER_ENV/bin/python"
CUDA_HOME=$("$SERVER_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13

CUDA_HOME="$CUDA_HOME" PATH="$SERVER_ENV/bin:$CUDA_HOME/bin:$PATH" \
CUDA_VISIBLE_DEVICES=0 \
PYTHON_BIN="$SERVER_PYTHON" \
MODEL_PATH="$WORK_DIR/models/Fast-RUA-27B-RL" \
SPEC_METHOD=none MAX_MODEL_LEN=16384 MAX_NUM_SEQS=1 \
  bash serving/serve_vllm.sh
```

## Terminal 2 · Start SAM3

Use the local ModelScope checkpoint. The service runs in the background after the start command succeeds.

```bash
cd /home/teleop-rw8/Projects/Fast-RUA

SAM3_PYTHON=/home/teleop-rw8/Projects/fast-rua-work/envs/sam3/bin/python \
SAM3_CHECKPOINT_PATH="$HOME/.cache/modelscope/models/facebook--sam3/snapshots/master/sam3.pt" \
  bash harness/scripts/sam3_service.sh start 0 18300

curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:18300/health
```

Continue once the model endpoint lists `fast-rua-qwen27b` and SAM3 reports `"ok": true`.

## Terminal 3 · Show SAM3 masks and agent responses

Open a spare terminal and leave this command running while you use the panel. [Open the local panel](http://127.0.0.1:8876)

```bash
cd /home/teleop-rw8/Projects/Fast-RUA
python3 harness/scripts/view_libero_episode.py
```

The panel opens the latest recorded episode under `runs/eval_libero/` immediately. To watch a fresh episode, keep the panel running and run the next block in Terminal 2. Its `--set record_live_view=true` option records SAM3 masks, model inputs, and tool-call arguments. In **Scene inspection**, switch between the simulator camera and recorded masks. Use **Expand image** for a closer look.

Under **Model turns**, select a turn and switch between **Response** and **Model input**. The input includes camera images, prior tool results, and tool definitions, and becomes available while the model is responding. **Follow latest** keeps the newest turn selected during a run. Episodes recorded before input capture was added show their existing replies and mask previews.

The GPU panel samples `nvidia-smi` about once per second. For each visible NVIDIA GPU, it shows utilization over the last 60 seconds, VRAM use, temperature, and power draw. These are whole-device measurements, so workloads such as vLLM, SAM3, and rendering contribute to the same readings when they share a GPU.

## Terminal 2 · Run the episode with the viewer

Paste the entire block into an Ubuntu desktop terminal with access to the local display. It writes the viewer to a temporary executable, checks state synchronization, and starts the episode.

```bash
cd /home/teleop-rw8/Projects/Fast-RUA
LIBERO_ENV="$PWD/harness/.venvs/bench-libero"

LIVE_VIEWER=$(mktemp /tmp/fast-rua-live-viewer.XXXXXX)

cat > "$LIVE_VIEWER" <<'PYTHON'
#!/usr/bin/env python3
"""Run the Fast-RUA LIBERO server with an optional desktop viewer for its live state."""
import runpy
import sys
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np
from rua_harness.benches.libero import protocol
from rua_harness.benches.libero import sim

SERVER_MODULE = "rua_harness.benches.libero.server"
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


class LiveLiberoSim(sim.LiberoSim):
    viewer = None

    def reset(self, seed):
        self.close_viewer()
        facts = super().reset(seed)
        if not glfw.init():
            raise RuntimeError("The LIBERO viewer needs a desktop terminal with an accessible display.")
        self.viewer_data = mujoco.MjData(self.model)
        self.viewer_state = np.empty(mujoco.mj_stateSize(self.model, STATE_SPEC))
        self.copy_viewer_state()
        self.viewer = mujoco.viewer.launch_passive(
            self.model, self.viewer_data, show_left_ui=False, show_right_ui=False
        )
        with self.viewer.lock():
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.viewer.cam.fixedcamid = self.model.camera(protocol.CAMERAS["agentview"]).id
        self.viewer.sync()
        return facts

    def copy_viewer_state(self):
        mujoco.mj_getState(self.model, self.data, self.viewer_state, STATE_SPEC)
        mujoco.mj_setState(self.model, self.viewer_data, self.viewer_state, STATE_SPEC)
        mujoco.mj_forward(self.model, self.viewer_data)

    def step(self, action):
        started = time.monotonic()
        result = super().step(action)
        if self.viewer and self.viewer.is_running():
            with self.viewer.lock():
                self.copy_viewer_state()
            self.viewer.sync()
            time.sleep(max(0.0, protocol.STEP_S - (time.monotonic() - started)))
        return result

    def close_viewer(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def close(self):
        self.close_viewer()
        super().close()


if sys.argv[1:] == ["--check"]:
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody></mujoco>'
    )
    checker = LiveLiberoSim.__new__(LiveLiberoSim)
    checker.model = model
    checker.data, checker.viewer_data = mujoco.MjData(model), mujoco.MjData(model)
    checker.viewer_state = np.empty(mujoco.mj_stateSize(model, STATE_SPEC))
    checker.data.qpos[0] = 0.25
    checker.copy_viewer_state()
    assert checker.viewer_data.qpos[0] == 0.25
    print("MuJoCo state synchronization OK")
elif sys.argv[1:3] == ["-m", SERVER_MODULE]:
    sim.LiberoSim = LiveLiberoSim
    sys.argv = [SERVER_MODULE, *sys.argv[3:]]
    runpy.run_module(SERVER_MODULE, run_name="__main__")
else:
    raise SystemExit("Use this executable as RUA_HARNESS_LIBERO_PYTHON for a local LIBERO episode.")
PYTHON

chmod u+x "$LIVE_VIEWER"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/harness/src" \
  "$LIBERO_ENV/bin/python" "$LIVE_VIEWER" --check &&

PATH="$LIBERO_ENV/bin:$PATH" env -u MODEL_PATH \
  API_BASE=http://127.0.0.1:18080/v1 \
  MODEL=fast-rua-qwen27b \
  SAM3_URL=http://127.0.0.1:18300 \
  RUA_HARNESS_PYTHON=/home/teleop-rw8/Projects/fast-rua-work/envs/server/bin/python \
  RUA_HARNESS_LIBERO_PYTHON="$LIVE_VIEWER" \
  RUA_HARNESS_LIBERO_ENV="$PWD/harness/.bench-data/libero-pro/env.sh" \
  TASK=libero_spatial_t0 SEED=0 \
  bash examples/eval/eval_libero.sh --set max_tokens=2048 --set record_live_view=true
```

This starts a fresh episode. The terminal prints a JSON summary with `success` and the `record` path under `runs/eval_libero/`. Press `Ctrl+C` in the evaluation terminal to stop early.

With live recording enabled, the headless launcher completed the task in 134 of 220 simulator steps and recorded 10 mask overlays and six agent turns. The MuJoCo launcher passed its state-copy check. A full run with the desktop window remains unverified.
