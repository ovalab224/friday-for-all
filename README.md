# F.R.I.D.A.Y. / J.A.R.V.I.S.

A local-first personal AI assistant engineered to run smoothly on modest hardware (~4 GB RAM budget) with dual personas (**Friday** and **Jarvis**), voice input/output, tool execution, web research, browser automation, MCP integration, and a clean blank-slate Second Brain knowledge graph.

Every new installation starts empty — no pre-loaded memories, no personal notes, no bundled API keys, and no pre-populated databases.

---

## Key Capabilities

- **Dual personas:** Switch between **Friday** (casual, female voice) and **Jarvis** (formal butler tone, male voice) over the same backend.
- **Voice & text modes:** Local STT (`faster-whisper` / `ctranslate2`), local TTS (`piper-tts` / `kokoro-onnx` / Windows SAPI fallback), plus CLI and local web chat UI (`ui/index.html`).
- **Auto-discovered skills (`skills/`):** Application launching, volume/brightness/system control, workspace file search and document summarization (`.txt`, `.md`, `.py`, `.json`, `.csv`, `.pdf`, `.docx`), web research (`ddgs`, `beautifulsoup4`), shell command runner with destructive-command confirmation gates, reminders, math verifier, and Second Brain notes.
- **Local-first routing + cloud LLM choice:** Fast local tool routing (`cactus-needle` + INT8 ONNX `all-MiniLM-L6-v2` embeddings) paired with optional cloud conversational backends (**Gemini**, **Claude / Anthropic**, **GPT / OpenAI**, **OpenRouter**, plus optional **Groq** / **NVIDIA NIM**) or a local `llama-server` HTTP endpoint.
- **Security & privacy layer (`security_core/`):** Redaction before outbound cloud requests, SSRF filtering, sensitive-file guards, and prompt-injection scanning.
- **Blank-slate Second Brain (`knowledge_core/`):** Pure-stdlib SQLite FTS5 associative notes graph and evidence store that starts completely empty at `model/memory/knowledge_graph.db`.

---

## Quick Start

### Prerequisites

- **Python 3.10+** (tested on Python 3.13)
- Windows is the primary target for native volume/brightness/COM integrations (cross-platform guards keep optional Windows dependencies out on macOS/Linux).
- A microphone/speaker for voice mode (text/web mode works without audio hardware).

### Run Friday

```bash
git clone https://github.com/ovalab224/friday-for-all.git
cd friday-for-all
python main.py
```

On Windows, you can also run `Friday.bat` (starts a local `llama-server` if a GGUF model and `llama-server.exe` are placed under `model/`, then launches `main.py --web`).

### What Happens on First Run

`main.py` automatically runs `setup_env.py` when `.setup_ready` is absent:

1. **Installs all Python dependencies** listed in `requirements.txt` via `pip install -r requirements.txt`.
2. **Checks native runtime libraries** (CTranslate2 / Windows DLL resolution).
3. **Prompts for cloud API key(s):** Enter **any one** key — **Gemini**, **Claude (Anthropic)**, **GPT (OpenAI)**, or **OpenRouter** — or enter multiple / all four. Input is hidden (`getpass`) and saved to `.env` (gitignored). You can also press Enter to skip and use a local compact model.
4. **Asks about your Second Brain:**
   - If you **already have one** (notes folder, Markdown vault, or compatible SQLite DB), enter its path to record `SECOND_BRAIN_PATH` or `SECOND_BRAIN_SOURCE_PATH` in `.env`.
   - If you **do not**, it asks whether you want to create one and prints a step-by-step setup guide if you say yes.
5. **Pre-warms local model caches** and writes `.setup_ready` so future launches skip setup.

Re-run setup anytime with:

```bash
python setup_env.py
```

---

## API Key Configuration

Copy `.env.example` to `.env` (or let first-run setup create it for you). Provide **any one** key, multiple keys, or all four:

| Provider | Environment variable | Default model |
| --- | --- | --- |
| **Google Gemini** | `GEMINI_API_KEY` | `gemini-2.5-flash` |
| **Anthropic Claude** | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` (override via `ANTHROPIC_MODEL`) |
| **OpenAI GPT** | `OPENAI_API_KEY` | `gpt-4o-mini` |
| **OpenRouter** | `OPENROUTER_API_KEY` | `google/gemini-2.5-flash` (override via `OPENROUTER_MODEL`) |

Optional additional providers: `GROQ_API_KEY`, `NVIDIA_API_KEY`.

You can also override the provider from the CLI:

```bash
python main.py --llm-provider anthropic
```

Allowed `--llm-provider` values: `gemini`, `anthropic`, `openai`, `openrouter`, `groq`, `local_http`.

Never commit `.env` or `.api_keys.json` — both are excluded by `.gitignore`.

---

## Second Brain Guide

Friday ships with an empty Second Brain engine (`knowledge_core/second_brain.py` + `skills/second_brain_skill.py`). Choose whichever approach fits you:

1. **Built-in (no extra setup):** Say or type:
   - `"Save a note to my second brain: <your note> #topic"`
   - `"Recall my second brain note about <topic>"`
   Notes and verified facts are stored locally in `model/memory/knowledge_graph.db` (gitignored).
2. **Plain Markdown vault (optional):** Create a folder such as `~/SecondBrain/` with subfolders like `notes/`, `projects/`, and `reference/`. One topic per `.md` file works cleanly with Obsidian, VS Code, or any editor. Set `SECOND_BRAIN_PATH` in `.env` during first-run setup (or later).
3. **Import a compatible SQLite node-graph DB (read-only):** Preview first with `--dry-run`, then re-run without it:

   ```bash
   python scripts/import_second_brain.py --source /path/to/your_notes.sqlite --dry-run
   python scripts/import_second_brain.py --source /path/to/your_notes.sqlite
   ```

   The importer opens your source database read-only, creates a verified backup of any existing `knowledge_graph.db`, and flags rows that look like secrets.

---

## Repository Layout

```text
friday-for-all/
├── main.py                    # Main voice/text/web assistant entrypoint
├── setup_env.py               # First-run installer, API key & Second Brain onboarding
├── key_manager.py             # API key loading, detection & masked .env saving
├── conversation_engine.py     # Cloud (Gemini/Claude/GPT/OpenRouter/Groq/NIM) & local HTTP LLM routing
├── app.py / web_chat.py       # Local web chat UI server
├── ui/index.html              # Web chat frontend
├── skills/                    # Auto-discovered assistant tool modules
├── knowledge_core/            # Blank-slate Second Brain, evidence graph & verifiers
├── security_core/             # Redaction, SSRF checks, file policy & prompt-injection scanner
├── mcp_servers/               # Local MCP server integrations
├── scripts/
│   └── import_second_brain.py # Optional read-only SQLite Second Brain importer
├── requirements.txt           # Complete Python dependency list
├── .env.example               # Placeholder configuration template
├── launch_friday.ps1          # Windows local llama-server + web launcher
├── Friday.bat                 # Double-click Windows launcher
├── LICENSE                    # Apache License 2.0
├── THIRD_PARTY_LICENSES.md    # Upstream open-source license texts & notes
└── THIRD_PARTY_NOTICES.md     # Additional component notices
```

---

## Privacy & Local State

- Runtime state (`model/`, `*.db*`, `.hardware_profile.json`, `.setup_ready`, `.env`, `.api_keys.json`, logs, audio buffers) is ignored by `.gitignore` and never stored in this repository.
- Outbound cloud prompts pass through `security_core/redactor.py` before leaving your machine.
- Local model weights are downloaded on demand and cached inside `model/` on first run.
- Optional **Obscura** binary (`obscura_bridge.py`) is not bundled; if you want local JS-to-Markdown stealth fetches, place `obscura.exe` at `tools/obscura/obscura.exe`, set `OBSCURA_BIN`, or add it to `PATH`.

---

## License & Third-Party Notices

Original project code is licensed under the **Apache License 2.0** — see [`LICENSE`](./LICENSE).

Adapted local-only patterns and optional external tools remain under their upstream licenses; see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
