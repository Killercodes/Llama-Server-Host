# Llama-Server-Host
> Gui for `llama-server` written in python

A tabbed `tkinter` desktop launcher for `llama-server.exe` (`llama.cpp`, targeting release `b13435`+) styled with `app.tcl` (`windows11_dark`), featuring a live command preview bar, background/non-topmost window behavior, and real-time server output logs.

## Features

- **6-Tab Configuration Layout**
  - **Model & Weights:** GGUF model (`-m`), Hugging Face repo (`-hf`), model alias (`-a`), multimodal projector (`--mmproj` + `--mmproj-offload`), LoRA adapter (`--lora` + `--lora-scaled`), and multi-model router (`--models-dir` + `--models-max`).
  - **Server & Network:** Bind host (`--host`), port (`--port`), HTTP threads (`--threads-http`), API key (`--api-key`), and API key file (`--api-key-file`).
  - **GPU & Offload:** GPU layers (`-ngl`), Flash Attention (`-fa`), devices (`-dev`), tensor split (`-ts`), KV offload (`-kvo` / `--no-kv-offload`), continuous batching (`-cb`), MoE cache fitting (`--moe-cache-fit`, `--moe-cache-mib`, `--moe-cache-cpu-share`), auto fit (`--fit`, `--fit-ctx`), CPU MoE layers (`--n-cpu-moe`), split mode (`-sm`), and main GPU (`-mg`).
  - **Context & Cache:** Context size (`-c`), parallel slots (`-np`), batch/uBatch sizes (`-b`, `-ub`), max tokens (`-n`), kept tokens (`--keep`), cache RAM/disk (`--cache-ram`, `--cache-disk`), and K/V cache types (`--cache-type-k`, `--cache-type-v`).
  - **CPU & Loading:** CPU and batch threads (`-t`, `-tb`), CPU mask/range (`-C`, `-Cr`), thread priority (`--prio`), `--no-mmap`, `--mlock`, idle unload timeout (`--sleep-idle-seconds`), and `--no-warmup`.
  - **API & Modes:** Jinja templates (`--jinja` / `--no-jinja`), `--pooling`, reasoning controls (`--reasoning-format`, `--reasoning-budget`, `--reasoning-effort`), `--chat-template-kwargs`, default sampling overrides (`--temp`, `--top-p`, `--min-p`, `--top-k`, `--repeat-penalty`), grammar/JSON schema (`--grammar`, `-j`), feature flags (`--embedding`, `--rerank`, `--metrics`, `--no-slots`), CORS origins, and SSL cert/key files.
- **Live Command Preview:** Read-only command bar above **Start Server** that updates dynamically as fields and flags change.
- **Process & Log Controls:** Start/stop `llama-server.exe`, stream stdout/stderr to a scrolling log console, clear logs, and open the Web UI in your browser.
- **Window & Theme Handling:** Loads `app.tcl` and applies `windows11_dark` while resetting `-topmost` so background windows remain clickable.

## Requirements

- **OS:** Windows (configured with `ServerExe = r"C:\llama-cpp\llama-server.exe"` and `CREATE_NO_WINDOW`).
- **Python:** Python 3.10+ with standard library `tkinter` / `ttk`.
- **Binary:** `llama-server.exe` from `llama.cpp` (release `b13435` or compatible).
- **Theme file (optional):** `app.tcl` providing the `windows11_dark` `ttk` theme in the script directory or current working directory.

## Setup & Usage

1. Place your GUI script (for example `llama_server_gui.py`) and `app.tcl` in your working folder.
2. Verify `ServerExe` at the top of the script points to your `llama-server.exe` binary:
   ```python
   ServerExe = r"C:\llama-cpp\llama-server.exe"
