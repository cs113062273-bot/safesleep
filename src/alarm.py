"""Audible alarm (non-blocking, rate limited)."""
import sys
import threading
import time


class Alarm:
    def __init__(self, enabled=True, min_gap=1.5):
        self.enabled, self.min_gap, self._t = enabled, min_gap, 0.0

    def _beep(self):
        try:
            if sys.platform == "win32":
                import winsound
                for f in (1200, 900, 1200):
                    winsound.Beep(f, 180)
            else:
                print("\a", end="", flush=True)
        except Exception:
            pass

    def ring(self):
        if self.enabled and time.time() - self._t > self.min_gap:
            self._t = time.time()
            threading.Thread(target=self._beep, daemon=True).start()
