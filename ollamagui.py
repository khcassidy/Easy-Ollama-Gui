#!/usr/bin/env python3
"""Ollama Runner: a Qt front end for a local Ollama server.

Linux port of ollamagui.ps1. Needs Python 3 and PyQt6 (or PyQt5).
"""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime

try:
    from PyQt6 import QtCore, QtGui, QtNetwork, QtWidgets
except ImportError:
    from PyQt5 import QtCore, QtGui, QtNetwork, QtWidgets

Qt = QtCore.Qt
W = QtWidgets
NO_ERROR = QtNetwork.QNetworkReply.NetworkError.NoError
GB = 1024 ** 3

STATE_DIR = os.path.join(os.environ.get('XDG_STATE_HOME') or os.path.expanduser('~/.local/state'),
                         'ollamagui')
SERVER_LOG = os.path.join(STATE_DIR, 'server.log')

KEEP_ALIVE = {
    'Default (5 min)': None, 'Immediately': '0', '1 minute': '1m', '5 minutes': '5m',
    '15 minutes': '15m', '30 minutes': '30m', '1 hour': '1h', '4 hours': '4h', 'Never': '-1',
}
CONTEXTS = ['Default', '2048', '4096', '8192', '16384', '32768', '65536', '131072']
# Environment for each GPU choice. Every variable named here is cleared before a start.
GPU_MODES = {
    'Auto (CUDA/ROCm)': {},
    'Vulkan': {'OLLAMA_VULKAN': '1'},
    'CPU only': {'CUDA_VISIBLE_DEVICES': '-1', 'HIP_VISIBLE_DEVICES': '-1',
                 'ROCR_VISIBLE_DEVICES': '-1', 'GGML_VK_VISIBLE_DEVICES': '-1'},
}
GPU_VARS = {k for env in GPU_MODES.values() for k in env}

# Terminal emulators, tried in order, with the flag that runs a command.
TERMINALS = [('konsole', '-e'), ('xfce4-terminal', '-x'), ('gnome-terminal', '--'),
             ('mate-terminal', '-x'), ('alacritty', '-e'), ('xterm', '-e'), ('urxvt', '-e')]

LOCAL_CLIENTS = {'127.0.0.1', '::1'}
ANSI = re.compile(r'\x1b\[[0-9;]*m')
GIN = re.compile(r'^\[GIN\] \S+ - (\S+) \|\s*(\d+) \|\s*(\S+) \|\s*(\S+) \| (\w+)\s+"([^"]+)"')
PROMPT_EVAL = re.compile(r'prompt eval time =\s*[\d.]+ ms /\s*(\d+) tokens.*?([\d.]+) tokens per second')
EVAL = re.compile(r'\|\s+eval time =\s*[\d.]+ ms /\s*(\d+) tokens.*?([\d.]+) tokens per second')
GEN_PATHS = re.compile(r'^/(api/(chat|generate)|v1/(chat/)?completions|v1/responses)')
POLL_PATHS = re.compile(r'^/api/(ps|tags|version)$')
MODEL_NAME = re.compile(r'^[\w.\-:/]+$')

GREEN, RED, BLUE, GREY = '#2a9d4f', '#c0392b', '#4169e1', '#888888'


# ---------- Helpers ----------
def duration_seconds(text):
    """Convert a Go duration such as '1m2.5s' or '850ms' to seconds."""
    scale = {'h': 3600, 'm': 60, 's': 1, 'ms': 1e-3, 'µs': 1e-6, 'μs': 1e-6, 'us': 1e-6, 'ns': 1e-9}
    return sum(float(v) * scale[u] for v, u in re.findall(r'([\d.]+)(h|ms|µs|μs|us|ns|m|s)', text))


def ollama_processes(sub):
    """(pid, uid) of every running 'ollama <sub>' process."""
    found = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                argv = f.read().split(b'\0')
            uid = os.stat(f'/proc/{pid}').st_uid
        except OSError:
            continue
        if len(argv) > 1 and os.path.basename(argv[0]) == b'ollama' and argv[1] == sub.encode():
            found.append((int(pid), uid))
    return found


def port_in_use(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(('127.0.0.1', port)) == 0


def lan_ip():
    """IPv4 address of the default route. UDP connect sends no packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('192.0.2.1', 9))
            return s.getsockname()[0]
    except OSError:
        return None


def run_quiet(argv):
    try:
        return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def tree(columns):
    t = W.QTreeWidget()
    t.setRootIsDecorated(False)
    t.setUniformRowHeights(True)
    t.setAlternatingRowColors(True)
    t.setHeaderLabels([c for c, _ in columns])
    for i, (_, width) in enumerate(columns):
        t.setColumnWidth(i, width)
    return t


def log_box():
    t = W.QPlainTextEdit()
    t.setReadOnly(True)
    t.setLineWrapMode(W.QPlainTextEdit.LineWrapMode.NoWrap)
    t.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
    t.setMaximumBlockCount(5000)
    return t


class ChatInput(W.QPlainTextEdit):
    """Text box that sends on Ctrl+Enter."""
    submit = QtCore.pyqtSignal()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and \
                e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.submit.emit()
            return
        super().keyPressEvent(e)


# ---------- Main window ----------
class Runner(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Ollama Runner')
        self.resize(1000, 760)
        self.setMinimumSize(820, 580)

        self.nam = QtNetwork.QNetworkAccessManager(self)
        self.nam.setProxy(QtNetwork.QNetworkProxy(QtNetwork.QNetworkProxy.ProxyType.NoProxy))
        self.history = []
        self.proc = None            # 'ollama serve' started from this window
        self.chat_reply = None
        self.chat_stopped = False
        self.ps_reply = None
        self.log_file = SERVER_LOG if os.path.exists(SERVER_LOG) else None
        self.log_pos = 0
        self.log_backfill = True    # First read shows recent history without announcing it
        self.log_rest = b''         # Partial last line from the previous read
        self.pending = None         # Timing lines seen before the matching [GIN] line
        self.remote_count = 0
        self.loaded_model = '?'
        self.last_run_key = None
        self.wait_tries = 0

        self._build_ui()

        self.live_timer = QtCore.QTimer(self, interval=2000, timeout=self.live_tick)
        self.wait_timer = QtCore.QTimer(self, interval=500, timeout=self.wait_tick)
        QtCore.QTimer.singleShot(0, self.on_shown)

    # ----- UI -----
    def _build_ui(self):
        # Server group
        self.cmb_gpu = self._combo(list(GPU_MODES), 'Auto (CUDA/ROCm)',
                                   'Auto uses CUDA (NVIDIA) or ROCm (AMD) when found.\n'
                                   'Vulkan sets OLLAMA_VULKAN=1. CPU only hides every GPU.')
        self.chk_net = W.QCheckBox('Allow network access')
        self.chk_net.setToolTip('Listen on 0.0.0.0 and set OLLAMA_ORIGINS=*.')
        self.num_port = W.QSpinBox()
        self.num_port.setRange(1024, 65535)
        self.num_port.setValue(11434)
        self.btn_start = W.QPushButton('Apply && Start')
        self.btn_stop = W.QPushButton('Stop')
        self.lbl_server = W.QLabel()
        f = self.lbl_server.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.1)
        self.lbl_server.setFont(f)
        self.lbl_versions = W.QLabel()
        self.lbl_gpu = W.QLabel()

        row1 = W.QHBoxLayout()
        for w in (W.QLabel('GPU:'), self.cmb_gpu, self.chk_net, W.QLabel('Port:'), self.num_port,
                  self.btn_start, self.btn_stop):
            row1.addWidget(w)
        row1.addStretch()
        row1.addWidget(self.lbl_server)
        row2 = W.QHBoxLayout()
        row2.addWidget(self.lbl_versions)
        row2.addSpacing(24)
        row2.addWidget(self.lbl_gpu)
        row2.addStretch()

        sep = W.QFrame()
        sep.setFrameShape(W.QFrame.Shape.HLine)
        sep.setFrameShadow(W.QFrame.Shadow.Sunken)

        self.cmb_keep = self._combo(list(KEEP_ALIVE), 'Default (5 min)',
                                    'OLLAMA_KEEP_ALIVE: how long an idle model stays in memory.')
        self.cmb_ctx = self._combo(CONTEXTS, 'Default',
                                   'OLLAMA_CONTEXT_LENGTH: tokens of context. More context uses more memory.')
        self.num_par = self._spin(16, 'OLLAMA_NUM_PARALLEL: requests each model serves at once. 0 = automatic.')
        self.num_max = self._spin(8, 'OLLAMA_MAX_LOADED_MODELS: models held in memory at once. 0 = automatic.')
        self.chk_flash = W.QCheckBox('Flash attention')
        self.chk_flash.setToolTip('OLLAMA_FLASH_ATTENTION: less memory for long context. '
                                  'Needed for a quantized KV cache.')
        self.cmb_kv = self._combo(['f16', 'q8_0', 'q4_0'], 'f16',
                                  'OLLAMA_KV_CACHE_TYPE: q8_0 halves cache memory with little quality loss. '
                                  'Needs flash attention.')
        self.chk_debug = W.QCheckBox('Debug logging')
        self.chk_debug.setToolTip('OLLAMA_DEBUG: verbose server logs on the Server output tab.')
        note = W.QLabel('Changes apply when you click Apply & Start.')
        note.setStyleSheet(f'color: {GREY}')

        row3 = W.QHBoxLayout()
        for w in (W.QLabel('Unload after:'), self.cmb_keep, W.QLabel('Context:'), self.cmb_ctx,
                  W.QLabel('Parallel:'), self.num_par, W.QLabel('Max loaded:'), self.num_max):
            row3.addWidget(w)
        row3.addStretch()
        row4 = W.QHBoxLayout()
        for w in (self.chk_flash, W.QLabel('KV cache:'), self.cmb_kv, self.chk_debug):
            row4.addWidget(w)
        row4.addStretch()
        row4.addWidget(note)

        grp_set = W.QGroupBox('Server')
        v = W.QVBoxLayout(grp_set)
        for layout in (row1, row2):
            v.addLayout(layout)
        v.addWidget(sep)
        for layout in (row3, row4):
            v.addLayout(layout)

        # Models group
        self.lst_models = W.QListWidget()
        self.btn_refresh = W.QPushButton('Refresh')
        self.btn_pull = W.QPushButton('Pull...')
        self.btn_term = W.QPushButton('Terminal')
        self.btn_term.setToolTip('Open "ollama run --verbose" for the selected model in a terminal.')
        self.btn_unload = W.QPushButton('Unload')
        self.btn_unload_all = W.QPushButton('Unload all')
        grp_mod = W.QGroupBox('Models')
        g = W.QGridLayout(grp_mod)
        g.addWidget(self.lst_models, 0, 0, 1, 6)
        g.addWidget(self.btn_refresh, 1, 0, 1, 2)
        g.addWidget(self.btn_pull, 1, 2, 1, 2)
        g.addWidget(self.btn_term, 1, 4, 1, 2)
        g.addWidget(self.btn_unload, 2, 0, 1, 3)
        g.addWidget(self.btn_unload_all, 2, 3, 1, 3)

        # Chat group
        self.txt_chat = W.QTextEdit(readOnly=True)
        self.txt_input = ChatInput()
        self.txt_input.setPlaceholderText('Type a message. Ctrl+Enter sends.')
        self.txt_input.setFixedHeight(self.fontMetrics().lineSpacing() * 4 + 12)
        self.btn_send = W.QPushButton('Send')
        self.btn_clear = W.QPushButton('New chat')
        self.lbl_busy = W.QLabel()
        grp_chat = W.QGroupBox('Chat')
        g = W.QGridLayout(grp_chat)
        g.addWidget(self.txt_chat, 0, 0, 1, 2)
        g.addWidget(self.txt_input, 1, 0, 2, 1)
        g.addWidget(self.btn_send, 1, 1)
        g.addWidget(self.btn_clear, 2, 1)
        g.addWidget(self.lbl_busy, 3, 0, 1, 2)
        g.setRowStretch(0, 1)

        split = W.QSplitter()
        split.addWidget(grp_mod)
        split.addWidget(grp_chat)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 700])

        tab_main = W.QWidget()
        v = W.QVBoxLayout(tab_main)
        v.addWidget(grp_set)
        v.addWidget(split, 1)

        # Activity tabs
        self.txt_log = log_box()
        self.txt_server = log_box()
        self.chk_hide_poll = W.QCheckBox('Hide GUI polling (GET /api/ps, /api/tags, /api/version from this PC)',
                                         checked=True)
        tab_srv = W.QWidget()
        v = W.QVBoxLayout(tab_srv)
        v.addWidget(self.chk_hide_poll)
        v.addWidget(self.txt_server)

        self.tv_req = tree([('Time', 80), ('Client', 130), ('Method', 70), ('Path', 240), ('Status', 60),
                            ('Duration', 100), ('Output tok/s', 90)])
        self.tv_run = tree([('Model', 240), ('Size', 90), ('VRAM', 90), ('On GPU', 70), ('Context', 80),
                            ('Unloads at', 100)])
        self.tv_perf = tree([('Time', 80), ('Source', 120), ('Model', 200), ('Prompt tok', 80),
                             ('Prompt tok/s', 90), ('Output tok', 80), ('Output tok/s', 90),
                             ('Load (s)', 70), ('Total (s)', 70)])

        self.tabs = W.QTabWidget()
        for widget, title in ((tab_main, 'Runner'), (self.txt_log, 'App log'), (tab_srv, 'Server output (live)'),
                              (self.tv_req, 'Requests'), (self.tv_run, 'Loaded models (live)'),
                              (self.tv_perf, 'Performance')):
            self.tabs.addTab(widget, title)
        self.setCentralWidget(self.tabs)

        # Events
        self.btn_start.clicked.connect(self.start_server)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_refresh.clicked.connect(lambda: (self.refresh_ps(), self.refresh_models()))
        self.btn_pull.clicked.connect(self.on_pull)
        self.btn_term.clicked.connect(self.on_terminal)
        self.btn_unload.clicked.connect(self.on_unload)
        self.btn_unload_all.clicked.connect(self.on_unload_all)
        self.btn_send.clicked.connect(self.on_send_button)
        self.txt_input.submit.connect(self.send_chat)
        self.btn_clear.clicked.connect(self.new_chat)

    def _combo(self, items, selected, tip):
        c = W.QComboBox()
        c.addItems(items)
        c.setCurrentText(selected)
        c.setToolTip(tip)
        return c

    def _spin(self, maximum, tip):
        s = W.QSpinBox()
        s.setRange(0, maximum)
        s.setSpecialValueText('Auto')
        s.setToolTip(tip)
        return s

    # ----- Helpers -----
    def base_url(self):
        return f'http://127.0.0.1:{self.num_port.value()}'

    def log(self, text):
        self.txt_log.appendPlainText(f'[{datetime.now():%H:%M:%S}] {text}')
        self.statusBar().showMessage(text)

    def api(self, path, body=None, done=None, timeout=5000):
        """Async call to the Ollama API. done(data, error) runs when it ends."""
        req = QtNetwork.QNetworkRequest(QtCore.QUrl(self.base_url() + path))
        req.setTransferTimeout(timeout)
        if body is None:
            reply = self.nam.get(req)
        else:
            req.setRawHeader(b'Content-Type', b'application/json')
            reply = self.nam.post(req, json.dumps(body).encode())

        def finished():
            reply.deleteLater()
            raw = bytes(reply.readAll())
            data, err = None, None
            if reply.error() == NO_ERROR:
                try:
                    data = json.loads(raw or b'{}')
                except ValueError as e:
                    err = f'Bad response: {e}'
            else:
                err = reply.errorString()
                try:
                    err = json.loads(raw)['error']
                except (ValueError, KeyError, TypeError):
                    pass
            if done:
                done(data, err)
        reply.finished.connect(finished)
        return reply

    def selected_model(self):
        item = self.lst_models.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def set_server_label(self, running):
        self.lbl_server.setText('Server: running' if running else 'Server: stopped')
        self.lbl_server.setStyleSheet(f'color: {GREEN if running else RED}')

    def open_terminal(self, script, *args):
        """Run a sh script in a new terminal window. args become $1, $2, ..."""
        # OLLAMA_HOST goes in the command, since a terminal may reuse a running instance's environment.
        cmd = ['sh', '-c', f'export OLLAMA_HOST=127.0.0.1:{self.num_port.value()}; {script}; '
               'printf "\\n[Press Enter to close] "; read _', 'sh', *args]
        candidates = [(os.environ['TERMINAL'], '-e')] if os.environ.get('TERMINAL') else []
        for name, flag in candidates + TERMINALS:
            exe = shutil.which(name)
            if exe:
                subprocess.Popen([exe, flag, *cmd], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
        self.log('No terminal emulator found. Set $TERMINAL to one that accepts -e.')
        return False

    # ----- Server -----
    def stop_servers(self):
        """Stop every 'ollama serve' this user owns. Returns how many were stopped."""
        self.btn_stop.setEnabled(False)
        try:
            return self._stop_servers()
        finally:
            self.btn_stop.setEnabled(True)

    def _stop_servers(self):
        me = os.getuid()
        mine = [pid for pid, uid in ollama_processes('serve') if uid == me]
        for pid in mine:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.monotonic() + 6
        while mine and time.monotonic() < deadline:
            if self.proc:
                self.proc.poll()    # reap our own child so it leaves /proc
            if not any(uid == me for _, uid in ollama_processes('serve')):
                break
            W.QApplication.processEvents()
            time.sleep(0.1)
        # Anything left is stuck: kill it, plus any model runners it left behind.
        for pid, uid in ollama_processes('serve') + ollama_processes('runner'):
            if uid == me:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        if self.proc:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            self.proc = None
        others = [pid for pid, uid in ollama_processes('serve') if uid != me]
        if others:
            self.log(f'An Ollama server owned by another user is running (PID {", ".join(map(str, others))}). '
                     'Stop it as root if it uses the same port.')
        return len(mine)

    def start_server(self):
        if not shutil.which('ollama'):
            self.log('ollama is not in PATH. Install it from https://ollama.com/download')
            return
        self.btn_start.setEnabled(False)
        try:
            env = os.environ.copy()

            # GPU
            for k in GPU_VARS:
                env.pop(k, None)
            for k, val in GPU_MODES[self.cmb_gpu.currentText()].items():
                env[k] = val
                self.log(f'{k}={val}')

            # Tuning
            flash = self.chk_flash.isChecked()
            kv = self.cmb_kv.currentText()
            if not flash and kv != 'f16':
                self.log('KV cache type is ignored because flash attention is off.')
            settings = {
                'OLLAMA_KEEP_ALIVE': KEEP_ALIVE[self.cmb_keep.currentText()],
                'OLLAMA_CONTEXT_LENGTH': None if self.cmb_ctx.currentText() == 'Default' else self.cmb_ctx.currentText(),
                'OLLAMA_NUM_PARALLEL': str(self.num_par.value()) if self.num_par.value() else None,
                'OLLAMA_MAX_LOADED_MODELS': str(self.num_max.value()) if self.num_max.value() else None,
                'OLLAMA_FLASH_ATTENTION': '1' if flash else None,
                'OLLAMA_KV_CACHE_TYPE': kv if flash and kv != 'f16' else None,
                'OLLAMA_DEBUG': '1' if self.chk_debug.isChecked() else None,
            }
            for k, val in settings.items():
                if val:
                    env[k] = val
                    self.log(f'{k}={val}')
                else:
                    env.pop(k, None)

            # Network
            port = self.num_port.value()
            if self.chk_net.isChecked():
                env['OLLAMA_HOST'] = f'0.0.0.0:{port}'
                env['OLLAMA_ORIGINS'] = '*'
                ip = lan_ip()
                if ip:
                    self.log(f'Other devices connect to http://{ip}:{port}')
                if os.access('/etc/rc.d/rc.firewall', os.X_OK):
                    self.log(f'rc.firewall is active. Allow inbound TCP {port} there if clients cannot connect.')
                self.log('WARNING: Ollama has no authentication. Anyone on the network can use it.')
            else:
                env['OLLAMA_HOST'] = f'127.0.0.1:{port}'
                env.pop('OLLAMA_ORIGINS', None)

            # A running server keeps its old settings, so stop it first.
            self.stop_servers()
            if port_in_use(port):
                self.log(f'Port {port} is still in use by another program. Stop it or choose another port.')
                self.btn_start.setEnabled(True)
                return

            self.log('Starting server...')
            # Server output goes to a file so the "Server output" tab can show it live,
            # and the server keeps running if this window is closed.
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(SERVER_LOG, 'wb') as out:
                self.proc = subprocess.Popen(['ollama', 'serve'], env=env, cwd=os.path.expanduser('~'),
                                             stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                             start_new_session=True)
            self.log_file, self.log_pos, self.log_rest, self.log_backfill = SERVER_LOG, 0, b'', False
            self.txt_server.clear()
            self.wait_tries = 0
            self.wait_timer.start()
        except Exception as e:
            self.log(f'Error: {e}')
            self.btn_start.setEnabled(True)

    def wait_tick(self):
        if self.proc and self.proc.poll() is not None:
            self.wait_timer.stop()
            self.log(f'The server exited with code {self.proc.returncode}. See the Server output tab.')
            self.proc = None
            self.btn_start.setEnabled(True)
            self.update_server_output()
            return
        self.wait_tries += 1
        tries = self.wait_tries

        def done(data, err):
            if not self.wait_timer.isActive():
                return
            if data is not None:
                self.wait_timer.stop()
                self.btn_start.setEnabled(True)
                self.log('Server is ready.')
                self.set_server_label(True)
                self.refresh_models()
            elif tries >= 30:
                self.wait_timer.stop()
                self.btn_start.setEnabled(True)
                self.log('The server did not start in 15 seconds.')
        self.api('/api/version', done=done, timeout=450)

    def on_stop(self):
        self.wait_timer.stop()
        self.btn_start.setEnabled(False)
        n = self.stop_servers()
        self.btn_start.setEnabled(bool(shutil.which('ollama')))
        self.log('Server stopped.' if n else 'No Ollama server owned by you was running.')
        QtCore.QTimer.singleShot(300, self.refresh_ps)

    # ----- Models -----
    def refresh_models(self):
        def done(data, err):
            keep = self.selected_model()
            self.lst_models.clear()
            if err:
                self.log('Could not read the model list. Start the server first.')
                return
            for m in data.get('models') or []:
                item = W.QListWidgetItem(f"{m['name']}  ({m.get('size', 0) / GB:.1f} GB)")
                item.setData(Qt.ItemDataRole.UserRole, m['name'])
                self.lst_models.addItem(item)
                if m['name'] == keep:
                    self.lst_models.setCurrentItem(item)
            if self.lst_models.count() and not self.lst_models.currentItem():
                self.lst_models.setCurrentRow(0)
            self.log(f'Found {self.lst_models.count()} model(s).')
        self.api('/api/tags', done=done)

    def on_pull(self):
        name, ok = W.QInputDialog.getText(self, 'Pull a model', 'Model name (for example llama3.2):')
        name = name.strip()
        if not ok or not name:
            return
        if not MODEL_NAME.match(name):
            self.log('Invalid model name.')
            return
        if self.open_terminal('ollama pull "$1"', name):
            self.log(f'Pull of {name} started in a new window. Click Refresh when it ends.')

    def on_terminal(self):
        m = self.selected_model()
        if m:
            self.open_terminal('ollama run "$1" --verbose', m)

    def unload(self, name):
        def done(data, err):
            self.log(f'Unload failed: {err}' if err else f'Unloaded {name}.')
        self.api('/api/generate', {'model': name, 'keep_alive': 0}, done, timeout=30000)

    def on_unload(self):
        m = self.selected_model()
        if m:
            self.unload(m)

    def on_unload_all(self):
        def done(data, err):
            if err:
                self.log(f'Unload failed: {err}')
            elif not data.get('models'):
                self.log('No models are loaded in memory.')
            else:
                for m in data['models']:
                    self.unload(m['name'])
        self.api('/api/ps', done=done)

    # ----- Chat -----
    def chat_write(self, text, color=None, bold=False, italic=False):
        cur = self.txt_chat.textCursor()
        cur.movePosition(QtGui.QTextCursor.MoveOperation.End)
        fmt = QtGui.QTextCharFormat()
        if color:
            fmt.setForeground(QtGui.QColor(color))
        if bold:
            fmt.setFontWeight(QtGui.QFont.Weight.Bold)
        fmt.setFontItalic(italic)
        cur.insertText(text, fmt)
        self.txt_chat.setTextCursor(cur)
        self.txt_chat.ensureCursorVisible()

    def on_send_button(self):
        if self.chat_reply:
            self.chat_stopped = True
            self.chat_reply.abort()
        else:
            self.send_chat()

    def send_chat(self):
        model = self.selected_model()
        text = self.txt_input.toPlainText().strip()
        if not model:
            W.QMessageBox.information(self, 'Ollama Runner', 'Select a model first.')
            return
        if not text or self.chat_reply:
            return

        self.chat_write('You: ', bold=True)
        self.chat_write(f'{text}\n\n')
        self.txt_input.clear()
        self.history.append({'role': 'user', 'content': text})

        req = QtNetwork.QNetworkRequest(QtCore.QUrl(self.base_url() + '/api/chat'))
        req.setRawHeader(b'Content-Type', b'application/json')
        req.setTransferTimeout(900_000)
        body = {'model': model, 'messages': self.history, 'stream': True}
        self.chat_reply = self.nam.post(req, json.dumps(body).encode())
        self.chat_model, self.chat_buf, self.chat_text = model, b'', ''
        self.chat_mode, self.chat_final, self.chat_error, self.chat_stopped = None, None, None, False
        self.chat_reply.readyRead.connect(self.on_chat_data)
        self.chat_reply.finished.connect(self.on_chat_done)
        self.btn_send.setText('Stop')
        self.lbl_busy.setText(f'{model} is thinking...')

    def on_chat_data(self, final=False):
        if self.chat_reply.isOpen():     # Closed after an abort.
            self.chat_buf += bytes(self.chat_reply.readAll())
        *lines, self.chat_buf = self.chat_buf.split(b'\n')
        if final:
            lines.append(self.chat_buf)
            self.chat_buf = b''
        for line in lines:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get('error'):
                self.chat_error = obj['error']
            msg = obj.get('message') or {}
            for mode, chunk in (('thinking', msg.get('thinking')), ('content', msg.get('content'))):
                if not chunk:
                    continue
                if self.chat_mode is None:
                    self.chat_write(f'{obj.get("model", self.chat_model)}: ', bold=True)
                elif self.chat_mode != mode:
                    self.chat_write('\n')
                self.chat_mode = mode
                if mode == 'thinking':
                    self.chat_write(chunk, color=GREY, italic=True)
                else:
                    self.chat_text += chunk
                    self.chat_write(chunk)
            if obj.get('done'):
                self.chat_final = obj

    def on_chat_done(self):
        reply = self.chat_reply
        self.on_chat_data(final=True)
        failed = reply.error() != NO_ERROR
        stats = ''
        if self.chat_final and not failed:
            self.history.append({'role': 'assistant', 'content': self.chat_text})
            stats = self.chat_stats(self.chat_final)
            self.chat_write(f'\n    [ {stats} ]\n\n', color=GREY)
            self.log(f'{self.chat_model}: {stats}')
        else:
            if self.chat_stopped:
                why = 'Stopped'
            else:
                why = f'Error: {self.chat_error or reply.errorString()}'
            if self.chat_mode:
                self.chat_write('\n')
            self.chat_write(f'[{why}]\n\n', color=RED)
            if self.chat_text:     # Keep a partial answer so the chat can continue.
                self.history.append({'role': 'assistant', 'content': self.chat_text})
            elif self.history:
                self.history.pop()
        reply.deleteLater()
        self.chat_reply = None
        self.lbl_busy.setText(stats)
        self.btn_send.setText('Send')

    def chat_stats(self, r):
        # Ollama reports durations in nanoseconds.
        out_tok, out_sec = int(r.get('eval_count', 0)), r.get('eval_duration', 0) / 1e9
        in_tok, in_sec = int(r.get('prompt_eval_count', 0)), r.get('prompt_eval_duration', 0) / 1e9
        load_sec, tot_sec = r.get('load_duration', 0) / 1e9, r.get('total_duration', 0) / 1e9
        out_rate = out_tok / out_sec if out_sec > 0 else 0
        in_rate = in_tok / in_sec if in_sec > 0 else 0
        self.add_perf_row([datetime.now().strftime('%H:%M:%S'), 'GUI', r.get('model', ''), in_tok,
                           f'{in_rate:,.0f}', out_tok, f'{out_rate:,.1f}', f'{load_sec:.2f}', f'{tot_sec:.2f}'])
        return (f'{out_rate:.1f} tok/s | {out_tok} tokens out | prompt {in_tok} tok @ {in_rate:,.0f} tok/s | '
                f'load {load_sec:.2f} s | total {tot_sec:.2f} s')

    def new_chat(self):
        if self.chat_reply:
            return
        self.txt_chat.clear()
        self.history.clear()
        self.lbl_busy.clear()

    # ----- Live activity -----
    def add_perf_row(self, values, color=None):
        item = W.QTreeWidgetItem([str(v) for v in values])
        if color:
            for i in range(len(values)):
                item.setForeground(i, QtGui.QBrush(QtGui.QColor(color)))
        self.tv_perf.insertTopLevelItem(0, item)

    def add_request_row(self, req, timing, notify):
        local = req['client'] in LOCAL_CLIENTS
        rate = f"{timing['out_rate']:.1f}" if timing and timing.get('out_rate') else ''
        item = W.QTreeWidgetItem([req['time'], req['client'], req['method'], req['path'],
                                  str(req['status']), req['duration'], rate])
        color = RED if req['status'] >= 400 else (None if local else BLUE)
        if color:
            for i in range(7):
                item.setForeground(i, QtGui.QBrush(QtGui.QColor(color)))
        self.tv_req.insertTopLevelItem(0, item)
        while self.tv_req.topLevelItemCount() > 500:
            self.tv_req.takeTopLevelItem(500)

        if local:
            return
        self.remote_count += 1
        self.tabs.setTabText(self.tabs.indexOf(self.tv_req), f'Requests ({self.remote_count} remote)')
        if timing:
            self.add_perf_row([req['time'], req['client'], self.loaded_model, timing.get('in_tok', ''),
                               f"{timing.get('in_rate', 0):,.0f}", timing.get('out_tok', ''),
                               f"{timing.get('out_rate', 0):,.1f}", '',
                               f"{duration_seconds(req['duration']):.2f}"], BLUE)
        if notify:
            msg = (f"Remote request from {req['client']}: {req['method']} {req['path']} -> "
                   f"{req['status']} in {req['duration']}")
            self.log(msg + (f' ({rate} tok/s)' if rate else ''))

    def update_server_output(self):
        if not self.log_file:
            return
        backfill = False
        try:
            with open(self.log_file, 'rb') as f:
                size = os.fstat(f.fileno()).st_size
                if size < self.log_pos:      # File was truncated by a new start.
                    self.log_pos, self.log_rest = 0, b''
                    self.txt_server.clear()
                if size == self.log_pos:
                    return
                if self.log_backfill:
                    # First read: load recent history, but do not announce old requests.
                    backfill, self.log_backfill = True, False
                    self.log_pos = max(0, size - 256 * 1024)
                f.seek(self.log_pos)
                new = f.read(size - self.log_pos)
                self.log_pos += len(new)
        except OSError:
            return

        *lines, self.log_rest = (self.log_rest + new).split(b'\n')
        show = []
        for raw in lines:
            line = ANSI.sub('', raw.decode('utf-8', 'replace').rstrip('\r'))
            if m := PROMPT_EVAL.search(line):
                self.pending = {'in_tok': int(m[1]), 'in_rate': float(m[2])}
            elif m := EVAL.search(line):
                if self.pending:
                    self.pending.update(out_tok=int(m[1]), out_rate=float(m[2]))
            elif m := GIN.match(line):
                req = {'time': m[1], 'status': int(m[2]), 'duration': m[3], 'client': m[4],
                       'method': m[5], 'path': m[6]}
                poll = req['client'] in LOCAL_CLIENTS and req['method'] == 'GET' and POLL_PATHS.match(req['path'])
                if poll:
                    if self.chk_hide_poll.isChecked():
                        continue
                else:
                    timing = self.pending if GEN_PATHS.match(req['path']) else None
                    self.add_request_row(req, timing, not backfill)
                    if timing:
                        self.pending = None
            show.append(line)
        if show:
            self.txt_server.appendPlainText('\n'.join(show))

    def refresh_ps(self):
        if self.ps_reply:      # Previous poll still running.
            return
        self.ps_reply = self.api('/api/ps', done=self.on_ps, timeout=1500)

    def on_ps(self, data, err):
        self.ps_reply = None
        run_tab = self.tabs.indexOf(self.tv_run)
        if err:
            self.set_server_label(False)
            self.tv_run.clear()
            self.last_run_key = None
            self.tabs.setTabText(run_tab, 'Loaded models (live)')
            return
        self.set_server_label(True)
        models = data.get('models') or []
        self.loaded_model = models[0]['name'] if len(models) == 1 else '?'
        self.tabs.setTabText(run_tab, f'Loaded models ({len(models)})')
        key = ';'.join(f"{m['name']}|{m.get('size_vram')}|{m.get('expires_at')}" for m in models)
        if key == self.last_run_key:     # No change, so no redraw.
            return
        self.last_run_key = key
        self.tv_run.clear()
        for m in models:
            size, vram = m.get('size', 0), m.get('size_vram', 0)
            gpu = f'{100 * vram / size:.0f} %' if size else '-'
            until = '-'
            if m.get('expires_at'):
                try:
                    t = datetime.fromisoformat(m['expires_at']).astimezone()
                    until = 'Never' if t.year > 2200 else t.strftime('%H:%M:%S')
                except ValueError:
                    pass
            self.tv_run.addTopLevelItem(W.QTreeWidgetItem([
                m['name'], f'{size / GB:.1f} GB', f'{vram / GB:.1f} GB', gpu,
                str(m.get('context_length') or '-'), until]))

    def live_tick(self):
        if self.proc and self.proc.poll() is not None and not self.wait_timer.isActive():
            self.log(f'The server exited with code {self.proc.returncode}. See the Server output tab.')
            self.proc = None
        self.update_server_output()
        self.refresh_ps()

    def on_shown(self):
        qt = QtCore.QT_VERSION_STR
        self.lbl_versions.setText(f'Python {sys.version.split()[0]} · Qt {qt}')
        if shutil.which('ollama'):
            m = re.search(r'version is\s*(\S+)', run_quiet(['ollama', '--version']))
            self.lbl_versions.setText(self.lbl_versions.text() + f'  ·  Ollama {m[1] if m else "?"}')
        else:
            self.lbl_versions.setText(self.lbl_versions.text() + '  ·  Ollama: NOT FOUND')
            self.btn_start.setEnabled(False)
            self.log('ollama is not in PATH. Install it from https://ollama.com/download')
        if shutil.which('nvidia-smi'):
            gpus = run_quiet(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'])
            if gpus:
                self.lbl_gpu.setText('GPU: ' + '; '.join(gpus.splitlines()))
        self.set_server_label(False)

        def done(data, err):
            if err:
                self.log('Server is not running. Click Apply & Start.')
            else:
                self.set_server_label(True)
                self.refresh_models()
        self.api('/api/version', done=done, timeout=2000)
        self.update_server_output()
        self.refresh_ps()
        self.live_timer.start()

    def closeEvent(self, e):
        self.live_timer.stop()
        self.wait_timer.stop()
        if self.chat_reply:
            self.chat_stopped = True
            self.chat_reply.abort()
        super().closeEvent(e)


def main():
    app = W.QApplication(sys.argv)
    app.setApplicationName('ollamagui')
    win = Runner()
    win.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
