# EasyOllamaGui

**Ollama Runner** is a small desktop front end for a local [Ollama](https://ollama.com) server. It lets you start
the server with the settings you pick, manage models, chat with them, and watch what the server is doing,
all without editing environment variables by hand.

It comes in two versions, each a single file:

| File | Platform | Toolkit |
|------|----------|---------|
| [ollamagui.py](ollamagui.py) | Linux | Python 3 + PyQt6 (or PyQt5) |
| [ollamagui.ps1](ollamagui.ps1) | Windows | PowerShell 5.1 + Windows Forms |

<img width="1010" height="801" alt="image" src="https://github.com/user-attachments/assets/ef49fce3-afa3-4763-83cc-95f6a1858a0b" />


## Features

- **Start and stop the server** with your settings applied. Each option maps to an `OLLAMA_*` environment
  variable, so you don't need to set them yourself.
- **Manage models**: list installed models, pull new ones, open `ollama run --verbose` in a terminal, and unload
  one or all models from memory.
- **Chat** with the selected model. The conversation history is kept until you click **New chat**. Each reply
  shows its speed and token counts.
- **Live monitoring tabs**:
  - **App log**: what the GUI has done.
  - **Server output (live)**: the server log as it is written. The GUI's own polling is hidden by default.
  - **Requests**: every HTTP request to the server. Requests from other machines are shown in blue and
    errors in red.
  - **Loaded models (live)**: models in memory, their size, VRAM use, GPU share, context and unload time.
  - **Performance**: prompt and output tokens per second for each chat, including chats from remote clients.

## Requirements

- [Ollama](https://ollama.com/download) installed, with `ollama` on your `PATH`.
- **Linux**: Python 3.8 or newer and PyQt6 (PyQt5 also works). PySide is not supported.
  On Python older than 3.11 the "Unloads at" column shows `-`.
- **Windows**: Windows PowerShell 5.1, which ships with Windows 10 and 11.

## Running it

### Linux

Install PyQt6 from your distribution, for example:

```sh
sudo apt install python3-pyqt6       # Debian / Ubuntu
sudo dnf install python3-pyqt6       # Fedora
sudo pacman -S python-pyqt6          # Arch
```

Or install it with pip (`pip install PyQt6`). Then run:

```sh
python3 ollamagui.py
```

### Windows

```powershell
powershell -ExecutionPolicy Bypass -File .\ollamagui.ps1
```

Run it once as administrator if you want it to add a firewall rule for network access (see below).

## Server settings

Settings take effect when you click **Apply & Start**. A running server keeps its old settings, so Apply & Start
stops it first and starts a new one.

| Setting | Environment variable | Notes |
|---------|---------------------|-------|
| GPU | see below | |
| Allow network access | `OLLAMA_HOST=0.0.0.0:<port>`, `OLLAMA_ORIGINS=*` | Off: listens on `127.0.0.1` only. |
| Port | `OLLAMA_HOST` | Default 11434. |
| Unload after | `OLLAMA_KEEP_ALIVE` | How long an idle model stays in memory. |
| Context | `OLLAMA_CONTEXT_LENGTH` | More context uses more memory. |
| Parallel | `OLLAMA_NUM_PARALLEL` | Requests each model serves at once. 0 = automatic. |
| Max loaded | `OLLAMA_MAX_LOADED_MODELS` | Models in memory at once. 0 = automatic. |
| Flash attention | `OLLAMA_FLASH_ATTENTION` | Less memory for long context. Needed for a quantized KV cache. |
| KV cache | `OLLAMA_KV_CACHE_TYPE` | `q8_0` halves cache memory with little quality loss. Ignored unless flash attention is on. |
| Debug logging | `OLLAMA_DEBUG` | Verbose server logs. |

GPU options:

- **Linux**: *Auto* uses CUDA (NVIDIA) or ROCm (AMD) when found. *Vulkan* sets `OLLAMA_VULKAN=1`.
  *CPU only* hides every GPU.
- **Windows**: the *Intel Arc GPU (Vulkan)* checkbox sets `OLLAMA_VULKAN=1` and `OLLAMA_IGPU_ENABLE=1`.

### Network access

> **Warning:** Ollama has no authentication. With network access on, anyone who can reach the port can use your
> server.

When network access is on, the App log shows the address other devices should use. On Windows, if no firewall
rule exists and the script runs as administrator, it adds an inbound rule for the port on the Private profile.
On Linux you need to open the port in your own firewall.

## Differences between the versions

| | Linux | Windows |
|---|---|---|
| Chat replies | Streamed as they are written, with a Stop button. Thinking output is shown in grey italics. | Shown when the reply is complete. |
| Stop | Stops only the `ollama serve` processes you own. | Stops every `ollama` and `ollama app` process, including the tray app. |
| Closing the window | The server keeps running. | The server keeps running. |
| Server log | `$XDG_STATE_HOME/ollamagui/server.log` (usually `~/.local/state/ollamagui/server.log`) | `%LOCALAPPDATA%\OllamaRunner\server.log`. If you didn't start the server from the GUI, it shows the tray app's log, `%LOCALAPPDATA%\Ollama\server.log`. |
| Terminal and Pull windows | Opens `$TERMINAL` if set, or the first one found of konsole, xfce4-terminal, gnome-terminal, mate-terminal, alacritty, xterm and urxvt. | Opens a new PowerShell window. |
| GPU info | Shows NVIDIA GPUs if `nvidia-smi` is installed. | Not shown. |

## Tips

- Press **Ctrl+Enter** in the chat box to send.
- After a pull finishes in its terminal window, click **Refresh** to see the new model.
- If the server is already running when the GUI opens, it connects to it without restarting it. Settings shown
  in the GUI only apply to servers started with Apply & Start.
