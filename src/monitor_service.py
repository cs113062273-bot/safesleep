"""Camera + models in a background thread, for the web app.

Runs the same per-frame pipeline and time-window rules as main.py (SafeSleep + SafetyMonitor),
then also feeds:
  - SleepTracker  (baby on the bed -> asleep; sessions saved to the database)
  - MovementMeter (baby box movement, a hunger cue)
The newest annotated frame is kept as JPEG for the browser's live video.

Web-app rules on top of main.py:
  - Nothing runs (no camera, no alarm, no beep) until a parent logs in:
    webapp.py calls start() after login and stop() on log out.
  - Leave button: leave() mutes alarms for --leave-mute seconds (60) while a
    parent takes the baby out, and ends the current sleep at that moment.
  - Alarm rules are only checked while a baby is on the bed. Before the baby
    is detected, or once it has been gone for --absent-after seconds, the
    status is "no baby" and nothing beeps. A fresh SafetyMonitor starts each
    time the baby (re)appears, so old frames never trigger an alarm.
"""
import threading
import time
from datetime import datetime

import cv2

from alarm import Beeper
from alarm_logic import ALARM, NO_BABY, OK, WARNING
from hunger import MovementMeter
from pipeline import SafeSleep
from sleep_routine import SleepTracker
from utils import load_config

RANK = {OK: 0, NO_BABY: 0, WARNING: 1, ALARM: 2}


class MonitorService:
    def __init__(self, args, store):
        self.args, self.store = args, store
        self.cfg = load_config(args.config)
        self.system = SafeSleep(self.cfg)
        self.beeper = None if args.no_sound or not self.cfg["alarm"]["sound"] else Beeper()
        self.sleep = self._new_tracker()

        self.frame_ready = threading.Condition()
        self.jpeg = None
        self.status = {"camera_ok": False, "paused": True, "message": "monitoring starts after log in"}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._leave_request = None      # set by leave(), handled in the camera thread
        self.mute_until = 0.0           # time.monotonic() until which alarms are off

    def _new_tracker(self):
        a, store = self.args, self.store
        return SleepTracker(sleep_after_s=a.sleep_after, wake_after_s=a.wake_after,
                            min_sleep_s=a.min_sleep, on_start=store.start_sleep,
                            on_end=lambda sid, s, e, keep: store.end_sleep(sid, e, keep))

    # ---------- public ----------
    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        """Start monitoring (called after a parent logs in). Does nothing if already running."""
        with self._lock:
            if self.running:
                return
            self._stop = threading.Event()
            self.sleep = self._new_tracker()
            self._set_status(camera_ok=False, message="starting camera...")
            self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
            self._thread.start()

    def leave(self):
        """Parent is taking the baby out of bed: no alarm/beep for --leave-mute
        seconds (each press starts a fresh countdown) and the sleep ends now."""
        self.mute_until = time.monotonic() + self.args.leave_mute
        self._leave_request = datetime.now()
        if self.beeper:
            self.beeper.active.clear()

    def stop(self, message="monitoring paused: log in to start it again"):
        """Stop monitoring (log out / server stop): camera off, beeper off, open sleep closed."""
        with self._lock:
            self._stop.set()
            if self._thread:
                self._thread.join(timeout=5)
            self._thread = None
            self.sleep.finish(datetime.now())
            if self.beeper:
                self.beeper.active.clear()
            with self.frame_ready:
                self.jpeg = None
            self._set_status(camera_ok=False, paused=True, message=message)

    def wait_frame(self, last, timeout=2.0):
        """Block until a frame newer than `last` exists; returns the JPEG bytes (or None)."""
        with self.frame_ready:
            if self.jpeg is last:
                self.frame_ready.wait(timeout)
            return self.jpeg

    # ---------- camera loop ----------
    def _open(self):
        src = self.args.source
        is_file = not src.isdigit()
        cap = cv2.VideoCapture(src if is_file else int(src))
        return cap, is_file

    def _run(self, stop):
        a = self.args
        start = time.monotonic()
        t_offset = 0.0          # keeps video time increasing when a file loops
        last_touch = 0.0
        monitor, last_baby_t = None, None   # SafetyMonitor exists only while a baby is on the bed
        prev_level, prev_reasons = OK, []
        movement = MovementMeter(window_s=60)
        while not stop.is_set():
            cap, is_file = self._open()
            if not cap.isOpened():
                self._set_status(camera_ok=False, message=f"cannot open source {a.source}; retrying")
                stop.wait(5)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            frame_idx, t = -1, t_offset
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % a.stride:
                    continue
                # Same time base as main.py: video time for files, wall clock for a camera.
                t = t_offset + frame_idx / fps if is_file else time.monotonic() - start
                now = datetime.now()
                tic = time.monotonic()

                # ---- same pipeline as main.py ----
                info = self.system.analyse(frame)
                present = info["baby"] is not None or bool(info["face_found"])
                # ---- Leave button ----
                if self._leave_request is not None:
                    self.sleep.leave(self._leave_request)
                    self._leave_request = None
                muted = time.monotonic() < self.mute_until
                if muted:
                    monitor = None               # no alarm while muted; fresh rules afterwards
                # ---- only judge safety while a baby is on the bed ----
                elif present:
                    if monitor is None:          # baby just (re)appeared: start with a clean history
                        monitor = self.system.monitor()
                    last_baby_t = t
                elif monitor is not None and t - last_baby_t > a.absent_after:
                    monitor = None               # baby gone long enough: alarms off
                if monitor is not None:
                    level, reasons = monitor.update(t, info["state"], info["face_found"])
                    if level == NO_BABY:
                        level, reasons = OK, []
                    if not present and RANK[level] > RANK[prev_level]:
                        # Baby not seen in this frame: don't START a new alarm/warning
                        # (one already going keeps going until --absent-after runs out).
                        level, reasons = prev_level, prev_reasons
                else:
                    level, reasons = OK, []
                prev_level, prev_reasons = level, reasons
                if self.beeper:
                    self.beeper.set(level == ALARM)
                # ---- sleep routine + movement ----
                # "On the bed" = a detector sees the baby or its face (the camera is pointed at the bed).
                asleep = self.sleep.update(t, now, present)
                if asleep and time.monotonic() - last_touch > 30:
                    self.store.touch_sleep(self.sleep.session_id, now)   # survives a crash/restart
                    last_touch = time.monotonic()
                movement.update(t, None if info["baby"] is None else tuple(map(float, info["baby"])))

                if muted:
                    banner = f"LEAVING | alarms muted {self.mute_until - time.monotonic():.0f}s"
                elif monitor is None:
                    banner = "NO BABY | alarms paused"
                else:
                    banner = None
                frame = self.system.draw(frame, level, reasons, info, banner)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])

                move = movement.score()
                self._set_status(
                    camera_ok=True, message="", baby_present=monitor is not None, level=level,
                    muted_s=round(self.mute_until - time.monotonic()) if muted else 0, reasons=reasons,
                    posture=max(info["probs"], key=info["probs"].get) if info["probs"] else None,
                    faces="-" if info["face_found"] is None else len(info["faces"]),
                    babies=int(info["baby"] is not None), objects=len(info["objects"]), on_bed=present,
                    asleep=asleep, sleep_start=self.sleep.start_dt, movement=round(move, 3),
                    restless=present and move >= a.restless,
                    process_ms=round((time.monotonic() - tic) * 1000))
                if ok:
                    with self.frame_ready:
                        self.jpeg = buf.tobytes()
                        self.frame_ready.notify_all()
                if is_file and not a.fast:
                    # Play files at their own speed, like a camera would deliver them.
                    time.sleep(max(0.0, a.stride / fps - (time.monotonic() - tic)))
            cap.release()
            if stop.is_set():
                return                   # stop() closes the sleep and clears the beeper
            if is_file and a.loop and not stop.is_set():
                t_offset = t + 1.0 / fps
                continue
            # Camera unplugged or video ended: close an open sleep at the last frame.
            self.sleep.finish(datetime.now())
            if self.beeper:
                self.beeper.active.clear()
            if is_file:
                self._set_status(camera_ok=False, message="video ended (use --loop to repeat)")
                return
            monitor = None
            self._set_status(camera_ok=False, message="camera stopped; retrying")
            stop.wait(5)

    def _set_status(self, **kw):
        self.status = kw     # replaced as a whole, so readers never see half an update
