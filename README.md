# Sky (`sky-agent`)

A clean-room, cross-platform (**macOS**, **Windows**, **Linux**) voice and screen computer-use agent inspired by OpenAI Skydive—architected to run on **any OpenAI-compatible cloud or local AI endpoint** (`OpenAI`, `OpenRouter`, `Ollama`, `LM Studio`, `vLLM`, `llama.cpp`, and `whisper.cpp`).

## Highlights

- **Universal OpenAI `/v1` Compatibility:** Swap between cloud frontier VLMs (`gpt-6.1-terra`, `gpt-4o`, OpenRouter) and 100% local inference (`Ollama`, `LM Studio`, `vLLM`, `llama-server`) with zero vendor SDK lock-in.
- **Tier-0 `<5 ms` Local Reflex Fast-Path:** Deterministic navigation commands (`scroll down`, `again`, `next tab`, `undo`, `zoom in`, `press mod+t`, `clear marks`, `stop`) execute locally in under 5 milliseconds with zero tokens spent.
- **Line-Streamed Execution & Mid-Task Barge-In Steering:** Streams 1-command-per-line DSL over SSE so Action #1 executes while Action #2 is still generating; submitting a new voice/text instruction immediately cancels and redirects the running plan.
- **Operate + On-Screen Teaching Overlay:** Supports physical mouse/keyboard actions (`CLICK`, `TYPE`, `KEY`, `SCROLL`, `DRAG`) **and** visual teaching marks (`ANNOTATE_CIRCLE`, `ANNOTATE_ARROW`, `ANNOTATE_NOTE`) with individual `×` close controls.
- **Code-Enforced Two-Tier Safety & Privacy Redaction:** Hard deterministic blocklist against shell/credential attacks, pre-send/pre-delete confirmation gates, optional fast-decider LLM scoring, double-`Esc` / >6px physical mouse takeover, and automatic redaction of password managers (`1Password`, `Bitwarden`, `KeePassXC`, `Keychain`).

## Quick Start

**1. Clone and enter the repository:**

```bash
git clone https://github.com/colabsolutionsllc/Sky.git
cd Sky
```

**2. Create a virtual environment and install:**

*macOS / Linux:*
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*Windows (PowerShell):*
```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

*(Optional: install `pip install -e ".[dev,gui]"` to add `pynput` for cross-platform live mouse/keyboard injection.)*

**3. Verify and launch Sky:**

Inspect OS drivers and OpenAI-compatible presets:
```bash
sky presets
sky doctor
```

Run a zero-key end-to-end streaming walkthrough (uses embedded OpenAI SSE simulator):
```bash
sky demo
```

Launch the interactive Control Pill and Annotated Desktop Studio:
```bash
sky serve --preset builtin-mock --mode live --port 8765
```

**Updating an existing clone:**

Pull the latest commits and refresh your editable install:
```bash
git pull origin main
pip install -e ".[dev,gui]"
```

## Connecting Cloud or Local OpenAI-Compatible Models

Local Ollama (Vision + Planning, $0/hr, zero data leaves machine):
```bash
ollama pull qwen2.5vl:7b
sky serve --preset ollama --model qwen2.5vl:7b
```

Local LM Studio (`lms server start` on port 1234):
```bash
sky serve --preset lmstudio --model qwen2.5-vl-7b-instruct
```

Self-hosted vLLM:
```bash
sky serve --preset vllm --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct
```

Cloud OpenAI API (`GPT-6.1 Terra`):
```bash
export OPENAI_API_KEY="sk-..."
sky serve --preset openai --model gpt-6.1-terra --decider gpt-4o-mini
```

Any custom OpenAI-compatible endpoint:
```bash
sky run "Bold the header row" --base-url https://your-gateway.example/v1 --api-key "..." --model your-vlm
```

## Nvidia DGX Spark & Multi-Endpoint LAN Setup

Save multiple local-network OpenAI-compatible endpoints (vLLM, NVIDIA NIM, Ollama, SGLang, llama.cpp) and swap between servers and models in one click from the HUD or CLI—with **$0 token cost**.

Auto-scan a DGX Spark host on your LAN (probes ports `8000`, `8001`, `11434`, `8080`, `1234`, `30000` and discovers all served `/v1/models`):
```bash
sky endpoints scan dgx-spark.local --activate
```

Or add named endpoints manually (URLs auto-normalize to `/v1` and probe available models):
```bash
sky endpoints add "DGX Spark vLLM" 192.168.1.50:8000 --model Qwen/Qwen2.5-VL-72B-Instruct --activate
sky endpoints add "DGX Spark Ollama" 192.168.1.50:11434 --model gemma4:27b --api-key ollama
```

Register extra models on an endpoint, probe all saved servers in parallel, and swap seamlessly:
```bash
sky endpoints add-model dgx-spark-ollama qwen2.5vl:32b
sky endpoints probe
sky endpoints use dgx-spark-ollama --model gemma4:27b
sky endpoints list
```

Import the included template (`examples/dgx-spark.endpoints.json`) after editing your DGX Spark IP:
```bash
sky endpoints import examples/dgx-spark.endpoints.json
```

Launch Sky directly against any saved endpoint profile (or swap live inside the Control Studio HUD):
```bash
sky serve --endpoint dgx-spark-vllm --mode live --port 8765
```
