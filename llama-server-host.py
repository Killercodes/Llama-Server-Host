import os
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import webbrowser

# Hardcoded path to llama-server.exe
ServerExe = r"C:\llama-cpp\llama-server.exe"


class LlamaServerGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("llama-server-host")
        self.root.geometry("840x640")
        self.root.minsize(700, 520)


        self.process: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None

        # Tab 1: Model & Server
        self.model_var = tk.StringVar()
        self.hf_repo_var = tk.StringVar()
        self.host_var = tk.StringVar(value="127.0.0.1")
        self.port_var = tk.StringVar(value="9931")
        self.alias_var = tk.StringVar()
        self.api_key_var = tk.StringVar()
        self.api_key_file_var = tk.StringVar()

        # Tab 2: GPU & Context
        self.ngl_var = tk.StringVar(value="99")
        self.fit_var = tk.StringVar(value="on")
        self.fit_ctx_var = tk.StringVar(value="4096")
        self.split_mode_var = tk.StringVar(value="layer")
        self.main_gpu_var = tk.StringVar(value="0")
        self.n_cpu_moe_var = tk.StringVar()
        self.ctx_var = tk.StringVar(value="4096")
        self.batch_var = tk.StringVar(value="2048")
        self.ubatch_var = tk.StringVar(value="512")
        self.parallel_var = tk.StringVar()
        self.n_predict_var = tk.StringVar()
        self.keep_var = tk.StringVar()
        self.ctk_var = tk.StringVar(value="f16")
        self.ctv_var = tk.StringVar(value="f16")

        # Tab 3: CPU & Loading
        self.threads_var = tk.StringVar()
        self.threads_batch_var = tk.StringVar()
        self.prio_var = tk.StringVar(value="0")
        self.load_mode_var = tk.StringVar(value="")  # Blank avoids --load-mode on older builds
        self.sleep_idle_var = tk.StringVar()
        self.no_warmup_var = tk.BooleanVar(value=False)

        # Tab 4: API & Modes
        self.jinja_mode_var = tk.StringVar(value="default")  # default | jinja | no-jinja
        self.embedding_var = tk.BooleanVar(value=False)
        self.rerank_var = tk.BooleanVar(value=False)
        self.pooling_var = tk.StringVar()
        self.metrics_var = tk.BooleanVar(value=False)
        self.slots_var = tk.BooleanVar(value=True)
        self.cors_origins_var = tk.StringVar()
        self.ssl_cert_var = tk.StringVar()
        self.ssl_key_var = tk.StringVar()

        self.status_var = tk.StringVar(value="Status: Stopped")

        self._apply_theme()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_theme(self) -> None:
        self.root.configure(bg="#252525")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        theme_path = os.path.join(script_dir, "app.tcl")
        if not os.path.isfile(theme_path):
            theme_path = os.path.join(os.getcwd(), "app.tcl")
        if os.path.isfile(theme_path):
            try:
                self.root.tk.call("source", theme_path.replace("\\", "/"))
                ttk.Style(self.root).theme_use("windows11_dark")
            except tk.TclError as exc:
                messagebox.showwarning("Theme Load Warning", f"Could not apply windows11_dark from app.tcl:\n{exc}")
        else:
            messagebox.showwarning("Theme Not Found", "Could not find app.tcl to load windows11_dark.")
        


    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 6}

        # Top summary of hardcoded ServerExe
        exe_banner = ttk.LabelFrame(self.root, text="Server Binary (Hardcoded)")
        exe_banner.pack(fill="x", **pad)
        ttk.Label(exe_banner, text=f"ServerExe: {ServerExe}", anchor="w").pack(fill="x", padx=8, pady=6)

        # Notebook tabs for llama-server features
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="x", **pad)

        tab_model = ttk.Frame(self.notebook, padding=8)
        tab_gpu = ttk.Frame(self.notebook, padding=8)
        tab_cpu = ttk.Frame(self.notebook, padding=8)
        tab_api = ttk.Frame(self.notebook, padding=8)

        self.notebook.add(tab_model, text="Model & Server")
        self.notebook.add(tab_gpu, text="GPU & Context")
        self.notebook.add(tab_cpu, text="CPU & Loading")
        self.notebook.add(tab_api, text="API & Modes")

        self._build_model_server_tab(tab_model)
        self._build_gpu_context_tab(tab_gpu)
        self._build_cpu_loading_tab(tab_cpu)
        self._build_api_modes_tab(tab_api)

        # Action controls
        ctrl_frame = ttk.Frame(self.root)
        ctrl_frame.pack(fill="x", padx=10, pady=4)

        self.start_btn = ttk.Button(ctrl_frame, text="Start Server", command=self._start_server)
        self.start_btn.pack(side="left", padx=(0, 6))

        self.stop_btn = ttk.Button(ctrl_frame, text="Stop Server", command=self._stop_server, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        self.webui_btn = ttk.Button(ctrl_frame, text="Open Web UI", command=self._open_webui)
        self.webui_btn.pack(side="left", padx=6)

        ttk.Button(ctrl_frame, text="Clear Logs", command=self._clear_logs).pack(side="right")

        # Console output
        log_frame = ttk.LabelFrame(self.root, text="Server Output")
        log_frame.pack(fill="both", expand=True, **pad)

        self.log_box = scrolledtext.ScrolledText(log_frame, wrap="word", state="disabled", font=("Cascadia Code", 9),bg="#252525",fg="cyan")
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

        # Status bar
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=(8, 4))
        status_bar.pack(fill="x", side="bottom")

    def _build_model_server_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)
        parent.columnconfigure(3, weight=1)

        ttk.Label(parent, text="GGUF Model (-m):").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.model_var).grid(row=0, column=1, columnspan=2, sticky="ew", padx=4, pady=4)
        ttk.Button(parent, text="Browse GGUF...", command=self._browse_model).grid(row=0, column=3, sticky="e", padx=4, pady=4)

        ttk.Label(parent, text="HF Repo (-hf):").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.hf_repo_var).grid(row=1, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Model Alias (-a):").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.alias_var).grid(row=1, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Host (--host):").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.host_var).grid(row=2, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Port (--port):").grid(row=2, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.port_var).grid(row=2, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="API Key (--api-key):").grid(row=3, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.api_key_var, show="*").grid(row=3, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="API Key File:").grid(row=3, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.api_key_file_var).grid(row=3, column=3, sticky="ew", padx=4, pady=4)

    def _build_gpu_context_tab(self, parent: ttk.Frame) -> None:
        for col in (1, 3):
            parent.columnconfigure(col, weight=1)

        kv_choices = ["", "f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"]

        ttk.Label(parent, text="GPU Layers (-ngl):").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.ngl_var).grid(row=0, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Auto Fit (--fit):").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=self.fit_var, values=["", "on", "off"], width=12).grid(row=0, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Min Fit Ctx (--fit-ctx):").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.fit_ctx_var).grid(row=1, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="CPU MoE Layers (--n-cpu-moe):").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.n_cpu_moe_var).grid(row=1, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Split Mode (-sm):").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=self.split_mode_var, values=["", "layer", "row", "tensor", "none"], width=12).grid(
            row=2, column=1, sticky="ew", padx=4, pady=4
        )

        ttk.Label(parent, text="Main GPU (-mg):").grid(row=2, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.main_gpu_var).grid(row=2, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Context Size (-c):").grid(row=3, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.ctx_var).grid(row=3, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Parallel Slots (-np):").grid(row=3, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.parallel_var).grid(row=3, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Batch Size (-b):").grid(row=4, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.batch_var).grid(row=4, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="uBatch Size (-ub):").grid(row=4, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.ubatch_var).grid(row=4, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Max Predict (-n):").grid(row=5, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.n_predict_var).grid(row=5, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Keep Tokens (--keep):").grid(row=5, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.keep_var).grid(row=5, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="KV Cache K (--cache-type-k):").grid(row=6, column=0, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=self.ctk_var, values=kv_choices, width=12).grid(row=6, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="KV Cache V (--cache-type-v):").grid(row=6, column=2, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=self.ctv_var, values=kv_choices, width=12).grid(row=6, column=3, sticky="ew", padx=4, pady=4)

    def _build_cpu_loading_tab(self, parent: ttk.Frame) -> None:
        for col in (1, 3):
            parent.columnconfigure(col, weight=1)

        ttk.Label(parent, text="CPU Threads (-t):").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.threads_var).grid(row=0, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Batch Threads (-tb):").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.threads_batch_var).grid(row=0, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Priority (--prio):").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=self.prio_var, values=["", "-1", "0", "1", "2", "3"], width=12).grid(
            row=1, column=1, sticky="ew", padx=4, pady=4
        )

        ttk.Label(parent, text="Load Mode (--load-mode):").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        ttk.Combobox(
            parent,
            textvariable=self.load_mode_var,
            values=["", "mmap", "mlock", "mmap+mlock", "none", "dio"],
            width=14,
        ).grid(row=1, column=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="Idle Unload Sec:").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.sleep_idle_var).grid(row=2, column=1, sticky="ew", padx=4, pady=4)

        ttk.Checkbutton(parent, text="Skip Warmup (--no-warmup)", variable=self.no_warmup_var).grid(
            row=2, column=2, columnspan=2, sticky="w", padx=4, pady=4
        )

    def _build_api_modes_tab(self, parent: ttk.Frame) -> None:
        for col in (1, 3):
            parent.columnconfigure(col, weight=1)

        ttk.Label(parent, text="Chat Template:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=self.jinja_mode_var, values=["default", "jinja", "no-jinja"], width=14).grid(
            row=0, column=1, sticky="ew", padx=4, pady=4
        )

        ttk.Label(parent, text="Pooling (--pooling):").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        ttk.Combobox(
            parent,
            textvariable=self.pooling_var,
            values=["", "none", "mean", "cls", "last", "rank"],
            width=14,
        ).grid(row=0, column=3, sticky="ew", padx=4, pady=4)

        flags_row = ttk.Frame(parent)
        flags_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=4)
        ttk.Checkbutton(flags_row, text="Embeddings (--embedding)", variable=self.embedding_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(flags_row, text="Rerank (--rerank)", variable=self.rerank_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(flags_row, text="Metrics (--metrics)", variable=self.metrics_var).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(flags_row, text="Slots Endpoint (--slots)", variable=self.slots_var).pack(side="left")

        ttk.Label(parent, text="CORS Origins:").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.cors_origins_var).grid(row=2, column=1, columnspan=3, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="SSL Cert File:").grid(row=3, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.ssl_cert_var).grid(row=3, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(parent, text="SSL Key File:").grid(row=3, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=self.ssl_key_var).grid(row=3, column=3, sticky="ew", padx=4, pady=4)

    def _browse_model(self) -> None:
        initial_dir = os.path.dirname(self.model_var.get()) if self.model_var.get() else os.getcwd()
        path = filedialog.askopenfilename(
            title="Select GGUF Model",
            initialdir=initial_dir,
            filetypes=[("GGUF Model files", "*.gguf"), ("All files", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def _append_log(self, text: str) -> None:
        def _write() -> None:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", text)
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.root.after(0, _write)

    def _clear_logs(self) -> None:
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _build_command(self) -> list[str] | None:
        exe_path = ServerExe.strip()
        model_path = self.model_var.get().strip()
        hf_repo = self.hf_repo_var.get().strip()
        host = self.host_var.get().strip() or "127.0.0.1"
        port = self.port_var.get().strip()

        if not exe_path or not os.path.isfile(exe_path):
            messagebox.showerror(
                "Executable Not Found",
                f"ServerExe does not point to a valid file:\n{exe_path}\n\nUpdate ServerExe at the top of the script.",
            )
            return None

        if not model_path and not hf_repo:
            messagebox.showerror("Missing Model", "Select a *.gguf model file (-m) or enter a Hugging Face repo (-hf).")
            return None

        if model_path:
            if not os.path.isfile(model_path):
                messagebox.showerror("Missing Model File", "The selected GGUF model file does not exist.")
                return None
            if not model_path.lower().endswith(".gguf"):
                messagebox.showwarning("Non-GGUF File", "The selected model file does not end with .gguf.")

        if not port.isdigit() or not (1 <= int(port) <= 65535):
            messagebox.showerror("Invalid Port", "Port must be a number between 1 and 65535.")
            return None

        cmd = [exe_path]

        if model_path:
            cmd.extend(["-m", model_path])
        if hf_repo:
            cmd.extend(["-hf", hf_repo])

        cmd.extend(["--host", host, "--port", port])

        if self.alias_var.get().strip():
            cmd.extend(["-a", self.alias_var.get().strip()])
        if self.api_key_var.get().strip():
            cmd.extend(["--api-key", self.api_key_var.get().strip()])
        if self.api_key_file_var.get().strip():
            cmd.extend(["--api-key-file", self.api_key_file_var.get().strip()])

        # GPU & Context
        if self.ngl_var.get().strip():
            cmd.extend(["-ngl", self.ngl_var.get().strip()])
        if self.fit_var.get().strip():
            cmd.extend(["--fit", self.fit_var.get().strip()])
        if self.fit_ctx_var.get().strip():
            cmd.extend(["--fit-ctx", self.fit_ctx_var.get().strip()])
        if self.n_cpu_moe_var.get().strip():
            cmd.extend(["--n-cpu-moe", self.n_cpu_moe_var.get().strip()])
        if self.split_mode_var.get().strip():
            cmd.extend(["-sm", self.split_mode_var.get().strip()])
        if self.main_gpu_var.get().strip():
            cmd.extend(["-mg", self.main_gpu_var.get().strip()])
        if self.ctx_var.get().strip():
            cmd.extend(["-c", self.ctx_var.get().strip()])
        if self.parallel_var.get().strip():
            cmd.extend(["-np", self.parallel_var.get().strip()])
        if self.batch_var.get().strip():
            cmd.extend(["-b", self.batch_var.get().strip()])
        if self.ubatch_var.get().strip():
            cmd.extend(["-ub", self.ubatch_var.get().strip()])
        if self.n_predict_var.get().strip():
            cmd.extend(["-n", self.n_predict_var.get().strip()])
        if self.keep_var.get().strip():
            cmd.extend(["--keep", self.keep_var.get().strip()])
        if self.ctk_var.get().strip():
            cmd.extend(["--cache-type-k", self.ctk_var.get().strip()])
        if self.ctv_var.get().strip():
            cmd.extend(["--cache-type-v", self.ctv_var.get().strip()])

        # CPU & Loading
        if self.threads_var.get().strip():
            cmd.extend(["-t", self.threads_var.get().strip()])
        if self.threads_batch_var.get().strip():
            cmd.extend(["-tb", self.threads_batch_var.get().strip()])
        if self.prio_var.get().strip():
            cmd.extend(["--prio", self.prio_var.get().strip()])
        if self.load_mode_var.get().strip():
            cmd.extend(["--load-mode", self.load_mode_var.get().strip()])
        if self.sleep_idle_var.get().strip():
            cmd.extend(["--sleep-idle-seconds", self.sleep_idle_var.get().strip()])
        if self.no_warmup_var.get():
            cmd.append("--no-warmup")

        # API & Modes
        jinja_mode = self.jinja_mode_var.get().strip()
        if jinja_mode == "jinja":
            cmd.append("--jinja")
        elif jinja_mode == "no-jinja":
            cmd.append("--no-jinja")

        if self.pooling_var.get().strip():
            cmd.extend(["--pooling", self.pooling_var.get().strip()])
        if self.embedding_var.get():
            cmd.append("--embedding")
        if self.rerank_var.get():
            cmd.append("--rerank")
        if self.metrics_var.get():
            cmd.append("--metrics")
        if not self.slots_var.get():
            cmd.append("--no-slots")
        if self.cors_origins_var.get().strip():
            cmd.extend(["--cors-origins", self.cors_origins_var.get().strip()])
        if self.ssl_cert_var.get().strip():
            cmd.extend(["--ssl-cert-file", self.ssl_cert_var.get().strip()])
        if self.ssl_key_var.get().strip():
            cmd.extend(["--ssl-key-file", self.ssl_key_var.get().strip()])

        return cmd

    def _start_server(self) -> None:
        if self.process is not None and self.process.poll() is None:
            messagebox.showinfo("Already Running", "llama-server is already running.")
            return

        cmd = self._build_command()
        if not cmd:
            return

        self._append_log(f"Launching: {' '.join(cmd)}\n")

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=creationflags,
            )
        except OSError as exc:
            messagebox.showerror("Launch Failed", f"Could not start llama-server:\n{exc}")
            self.process = None
            return

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set(
            f"Status: Running (PID {self.process.pid}) on http://{self.host_var.get().strip()}:{self.port_var.get().strip()}"
        )

        self._reader_thread = threading.Thread(target=self._stream_output, daemon=True)
        self._reader_thread.start()

    def _stream_output(self) -> None:
        proc = self.process
        if proc and proc.stdout:
            for line in proc.stdout:
                self._append_log(line)
            proc.wait()

        exit_code = proc.returncode if proc else None
        self.process = None

        def _on_exit() -> None:
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            self.status_var.set(f"Status: Stopped (exit code: {exit_code})")
            self._append_log(f"\n[Process exited with code {exit_code}]\n")

        self.root.after(0, _on_exit)

    def _stop_server(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self._append_log("\n[Stopping server...]\n")
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def _open_webui(self) -> None:
        host = self.host_var.get().strip() or "127.0.0.1"
        connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        port = self.port_var.get().strip() or "9931"
        webbrowser.open(f"http://{connect_host}:{port}")

    def _on_close(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self._stop_server()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = LlamaServerGUI(root)
    root.mainloop()
