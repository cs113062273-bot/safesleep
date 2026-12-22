"""Beeps in a background thread while the alarm is active (Windows; elsewhere the terminal bell)."""
import threading
import time


class Beeper:
    def __init__(self):
        self.active = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def set(self, on):
        (self.active.set if on else self.active.clear)()

    def _run(self):
        while True:
            if self.active.is_set():
                try:
                    import winsound
                    winsound.Beep(1000, 300)
                except Exception:
                    print("\a", end="", flush=True)
                time.sleep(0.7)
            else:
                time.sleep(0.1)
