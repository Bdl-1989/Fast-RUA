# Run Fast-RUA inference locally

Serve the released `Fast-RUA-27B-RL` checkpoint through a local OpenAI-compatible API. The launch command below is configured for one GPU.

## Install the server and download the checkpoint

```bash
cd /home/teleop-rw8/Projects/Fast-RUA
export WORK_DIR=/home/teleop-rw8/Projects/fast-rua-work

bash scripts/install.sh server

"$WORK_DIR/bin/uvx" --from huggingface_hub hf download \
  Haodong082399/Fast-RUA-27B-RL \
  --local-dir "$WORK_DIR/models/Fast-RUA-27B-RL"
```

The `server` target creates the Python environment under `$WORK_DIR/envs/server`. The download command uses the checkpoint ID from the root README and stores the weights under `$WORK_DIR/models/`. [Installation guide](installation.md#3-online-rl-model-serving--pinned-simulator-runtimes-scriptsinstallsh) · [Server installer](../../scripts/install/server/install.sh) · [Checkpoint list](../../README.md#model-checkpoints)

## Start the server

Run this in the same terminal after the checkpoint download finishes. FlashInfer compiles its sampler during startup. The launch command puts the bundled `nvcc` and the server environment’s `ninja` on `PATH` so FlashInfer can run both tools.

```bash
SERVER_ENV="$WORK_DIR/envs/server"
SERVER_PYTHON="$SERVER_ENV/bin/python"
CUDA_HOME=$("$SERVER_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13

CUDA_HOME="$CUDA_HOME" PATH="$SERVER_ENV/bin:$CUDA_HOME/bin:$PATH" \
CUDA_VISIBLE_DEVICES=0 \
PYTHON_BIN="$SERVER_PYTHON" \
MODEL_PATH="$WORK_DIR/models/Fast-RUA-27B-RL" \
SPEC_METHOD=none MAX_MODEL_LEN=8192 MAX_NUM_SEQS=1 \
  bash serving/serve_vllm.sh
```

`SPEC_METHOD=none` selects standard vLLM and requires only the main checkpoint. This example uses GPU `0`, an 8,192-token context, and at most one concurrent sequence. [Serving guide](../../serving/README.md) · [Launcher](../../serving/serve_vllm.sh)

From another terminal, check that the server lists the model.

```bash
curl -f http://127.0.0.1:18080/v1/models
```

## Test image inference

With the server running, open another terminal at the repository root. This request asks the model to locate a blue block in a synthetic workcell image, flag nearby obstacles, and suggest the next observation before grasp planning. [Sample JPEG](../../assets/fast-rua-workcell.jpg)

```bash
python3 - assets/fast-rua-workcell.jpg <<'PY' |
import base64
import json
import sys
from pathlib import Path

image = base64.b64encode(Path(sys.argv[1]).read_bytes()).decode("ascii")
prompt = (
    "Inspect this workcell image. The target is the blue block. Report its approximate location "
    "in the image, nearby obstacles or occlusions, and the next observation needed before "
    "planning a grasp. Use visible evidence and omit metric distances and robot poses. "
    "Return JSON with target_status (visible, ambiguous, or not_visible), image_location "
    "(string or null), visible_obstacles (list of strings), and next_observation (string)."
)

print(json.dumps({
    "model": "fast-rua-qwen27b",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
    ]}],
    "temperature": 0,
    "max_tokens": 384,
}))
PY
curl --noproxy '*' --connect-timeout 3 --max-time 90 --fail-with-body -sS \
  http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @- | jq -r '.choices[0].message.content'
```

The `jq` filter prints the model’s message text, including any Markdown code fences the model added. The model returned the following content for the sample image.

```json
{
  "target_status": "visible",
  "image_location": "center of the image, on the gray platform",
  "visible_obstacles": [
    "red block to the right",
    "gray block to the left"
  ],
  "next_observation": "Check the top face of the blue block for any occlusions or surface features before planning the grasp."
}
```
