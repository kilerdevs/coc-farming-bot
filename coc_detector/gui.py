"""Tkinter control panel for the Clash of Clans farming bot."""

import logging
import queue
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk

import bot_core
import bot_logging
import config as config_module
import settings_gui
import stats as stats_module


class QueueLogHandler(logging.Handler):
    """Logging handler that pushes formatted records onto a queue for the GUI thread."""

    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        self.log_queue.put(self.format(record))


class BotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("COC Farming Bot")

        self.config = config_module.load_config()
        self.stats = stats_module.load_stats(
            bot_core.BASE_DIR / self.config["paths"]["stats_file"]
        )

        self.log_queue = queue.Queue()
        self.stats_queue = queue.Queue()

        self.stop_event = threading.Event()
        self.bot_thread = None
        self.runner = None

        self._build_widgets()
        self._setup_logging()
        self._refresh_stats_labels()

        self.root.after(150, self._poll_queues)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_widgets(self):
        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill=tk.X)

        self.start_button = ttk.Button(controls, text="Start", command=self.start_bot)
        self.start_button.pack(side=tk.LEFT, padx=(0, 5))

        self.stop_button = ttk.Button(controls, text="Stop", command=self.stop_bot, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT)

        self.settings_button = ttk.Button(controls, text="Settings...", command=self.open_settings)
        self.settings_button.pack(side=tk.LEFT, padx=5)

        self.status_label = ttk.Label(controls, text="Status: stopped")
        self.status_label.pack(side=tk.LEFT, padx=20)

        stats_frame = ttk.LabelFrame(self.root, text="Stats", padding=10)
        stats_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.stats_labels = {}
        fields = [
            ("cycles", "Cycles"),
            ("earned_gold_total", "Gold earned"),
            ("earned_elixir_total", "Elixir earned"),
            ("earned_dark_elixir_total", "Dark Elixir earned"),
        ]
        for i, (key, label) in enumerate(fields):
            ttk.Label(stats_frame, text=f"{label}:").grid(row=0, column=i * 2, sticky="w", padx=(0, 5))
            value_label = ttk.Label(stats_frame, text="0", font=("Segoe UI", 10, "bold"))
            value_label.grid(row=0, column=i * 2 + 1, sticky="w", padx=(0, 20))
            self.stats_labels[key] = value_label

        log_frame = ttk.LabelFrame(self.root, text="Log", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.log_text = scrolledtext.ScrolledText(log_frame, height=20, state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _setup_logging(self):
        handler = QueueLogHandler(self.log_queue)
        self.logger = bot_logging.setup_logging(
            log_file=bot_core.BASE_DIR / self.config["paths"]["log_file"],
            extra_handlers=[handler],
        )

    # ------------------------------------------------------------------
    # Bot control
    # ------------------------------------------------------------------

    def start_bot(self):
        if self.bot_thread and self.bot_thread.is_alive():
            return

        self.stop_event = threading.Event()
        self.runner = bot_core.BotRunner(
            config=self.config,
            stats=self.stats,
            logger=self.logger,
            stop_event=self.stop_event,
            on_stats_update=self._on_stats_update,
        )

        self.bot_thread = threading.Thread(target=self._run_bot, daemon=True)
        self.bot_thread.start()

        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.settings_button.config(state=tk.DISABLED)
        self.status_label.config(text="Status: running")

    def stop_bot(self):
        self.stop_event.set()
        self.status_label.config(text="Status: stopping...")
        self.stop_button.config(state=tk.DISABLED)

    def open_settings(self):
        settings_gui.SettingsWindow(self.root, self.config, on_save=self._on_settings_saved)

    def _on_settings_saved(self, new_config):
        self.config = new_config
        self.logger.info("Settings saved.")

    def _run_bot(self):
        try:
            self.runner.run()
        except Exception:
            self.logger.exception("Bot crashed unexpectedly.")
        finally:
            self.log_queue.put("__BOT_STOPPED__")

    def _on_stats_update(self, stats):
        # Called from the bot thread; hand off to the GUI thread via queue.
        self.stats_queue.put(dict(stats))

    # ------------------------------------------------------------------
    # GUI polling
    # ------------------------------------------------------------------

    def _poll_queues(self):
        while not self.log_queue.empty():
            message = self.log_queue.get_nowait()
            if message == "__BOT_STOPPED__":
                self._on_bot_stopped()
                continue
            self._append_log(message)

        while not self.stats_queue.empty():
            self.stats = self.stats_queue.get_nowait()
            self._refresh_stats_labels()

        self.root.after(150, self._poll_queues)

    def _append_log(self, message):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _refresh_stats_labels(self):
        for key, label in self.stats_labels.items():
            label.config(text=str(self.stats.get(key, 0)))

    def _on_bot_stopped(self):
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.settings_button.config(state=tk.NORMAL)
        self.status_label.config(text="Status: stopped")

    def _on_close(self):
        self.stop_event.set()
        self.root.destroy()


def main():
    root = tk.Tk()
    root.geometry("700x500")
    BotGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
