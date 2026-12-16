# Sky (`sky-agent`) — Cross-Platform Clean-Room Architecture

`sky-agent` is a clean-room, cross-platform (**macOS**, **Windows**, **Linux**) real-time screen and voice computer-use agent that connects to **any OpenAI-compatible API**—whether hosted in the cloud (OpenAI `gpt-6.1-terra` / `gpt-4o`, OpenRouter, Together, Groq) or running 100% locally (Ollama, LM Studio, vLLM, `llama.cpp`, and `whisper.cpp`).

## 1. Architectural Overview (5-Lane Pipeline)

1. **Tier-0 Local Reflex Lane (`sky/reflex.py` — `<5 ms`):**
   - Intercepts deterministic navigation and editing commands (`scroll down`, `next tab`, `undo`, `zoom in`, `press mod+t`, `again`, `clear annotations`, `stop`) directly on-device with zero LLM round-trip.
   - Automatically normalizes OS modifier shortcuts (`mod` -> `command` on macOS, `ctrl` on Windows/Linux).
2. **Change-Gated Perception & Privacy Masking (`sky/capture.py`):**
   - Captures desktop frames across macOS/Windows/Linux (`mss` + native OS fallbacks + virtual headless canvas) and computes a 64-bit perceptual difference hash (`dHash`).
   - Static screens emit **0 frames** (preventing idle token burn); UI transitions trigger adaptive burst frames.
   - Normalized `0..1000` coordinate grid eliminates Retina / HiDPI scaling drift across platforms.
   - Redacts sensitive windows (`1Password`, `Bitwarden`, `KeePassXC`, `Keychain`) before frames leave the device.
3. **Zero-SDK OpenAI-Compatible Streaming Client (`sky/client.py`):**
   - Pure async `httpx` Server-Sent Events (SSE) client speaking standard `POST /v1/chat/completions` (vision + streaming text) and `POST /v1/audio/transcriptions` (OpenAI Whisper or local `whisper.cpp` server).
   - Decouples **Planner** (`SKY_BASE_URL` / `SKY_PLANNER_MODEL`) from **Fast Decider** (`SKY_DECIDER_BASE_URL` / `SKY_DECIDER_MODEL`) so you can pair a strong cloud or local VLM with an ultra-fast 1B-3B decider or offline deterministic rules.
4. **Line-Streamed Action DSL & Barge-In Session Loop (`sky/dsl.py`, `sky/session.py`):**
   - Parses one command per line (`CLICK`, `DOUBLE_CLICK`, `RIGHT_CLICK`, `MOVE`, `DRAG`, `TYPE`, `KEY`, `SCROLL`, `WAIT`, `ANNOTATE_CIRCLE`, `ANNOTATE_ARROW`, `ANNOTATE_NOTE`, `CLEAR_ANNOTATIONS`, `SAY`, `DONE`) as SSE chunks arrive, dispatching Action 1 while the model is still streaming Action 2.
   - New voice/text steering cancels the active `asyncio` task immediately, flushes pending actions, grabs a fresh frame, and replans mid-flight.
5. **Code-Enforced Two-Tier Safety & Hardware Preemption (`sky/safety.py`, `sky/os_driver.py`):**
   - **Hard Code Rules:** Outright blocks destructive shell/system payloads (`rm -rf`, `mkfs`, `format`, fork bombs) and forces user confirmation countdowns before irreversible actions (`send`, `delete`, `pay`, `checkout`, `password`, `sudo`, app quit).
   - **Independent Fast-Decider Check:** Optional bounded JSON risk evaluation via the Decider endpoint with automatic fallback to local rules.
   - **Human Priority:** >6 px physical mouse delta or double-`Esc` within 1.0s immediately aborts execution and releases held modifier keys.

## 2. OpenAI-Compatible Endpoint Presets

| Preset | Base URL | Example Planner VLM | Example Fast Decider | API Key Required? |
| :--- | :--- | :--- | :--- | :--- |
| `openai` | `https://api.openai.com/v1` | `gpt-6.1-terra` / `gpt-4o` | `gpt-6-luna` / `gpt-4o-mini` | Yes (`OPENAI_API_KEY`) |
| `openrouter` | `https://openrouter.ai/api/v1` | `openai/gpt-6.1-terra` / `qwen/qwen3-vl-32b-instruct` | `meta-llama/llama-3.3-8b-instruct` | Yes (`OPENROUTER_API_KEY`) |
| `ollama` | `http://127.0.0.1:11434/v1` | `qwen3-vl:2b` / `qwen2.5vl:7b` | `qwen3:1.7b` (or `local-rules`) | No (`ollama`) |
| `lmstudio` | `http://127.0.0.1:1234/v1` | Loaded GGUF VLM (`qwen2.5-vl`, `gemma-3`) | Loaded fast model or `local-rules` | No (`lm-studio`) |
| `vllm` | `http://127.0.0.1:8000/v1` | `Qwen/Qwen2.5-VL-7B-Instruct` | Same or `local-rules` | Optional (`EMPTY`) |
| `llamacpp` | `http://127.0.0.1:8080/v1` | `llama-server` multimodal model | `local-rules` | No (`llamacpp`) |
