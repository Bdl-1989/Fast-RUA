# Fast-RUA Local Serving & Real-Robot Deployment (`serving/`)

Provides local OpenAI-compatible serving for `Qwen3.8-27B` checkpoints using **standard vLLM by default**, with **optional DFlash2 speculative decoding** for sub-second (`<1 s`) real-robot inference.

## Scripts
- `serve_vllm.sh` **(Default)**: Standard multi-GPU (`TP=2`) vLLM serving in non-thinking tool-calling mode (`qwen3_xml` parser, `enable_thinking=false`, `temperature=0.0`). Set `DRAFT_MODEL=/path/to/Qwen3.8-27B-DFlash2` to opt into DFlash2 speculative decoding.
- `serve_dflash.py`: Python launcher that runs standard vLLM by default and enables **DFlash2 speculative decoding** (`num_speculative_tokens=7`, prefix caching, chunked prefill) when `--draft-model` is provided.
- `local_gateway.py`: Lightweight local HTTP capture gateway forwarding harness episode requests with deterministic `chat_template_kwargs={"enable_thinking": false}`, `stream=false`, and configurable `temperature` / `top_p`.

## Decoding Settings
- **Default (paper benchmarks)**: standard vLLM (`serve_vllm.sh`), `enable_thinking=false`, `temperature=0.0`, `top_p=1.0`.
- **Optional sub-second real-robot serving**: enable DFlash2 via `DRAFT_MODEL=/path/to/Qwen3.8-27B-DFlash2` or `python3 serving/serve_dflash.py --model ... --draft-model ...`.
- **Long-horizon tasks (e.g., Tower of Hanoi)**: mild sampling such as `--temperature 0.35 --top-p 0.9` helps avoid repetitive loops when recovering from joint limits.
- **Context budget**: setting `max_tokens=2048`–`4096` prevents very long multi-turn trajectories (~100 turns) from exceeding the context window.
