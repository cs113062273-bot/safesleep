"""Camera + models in a background thread, for the web app.

Runs the SAME per-frame pipeline as main.py (same models, same helper
functions imported from main.py, same SafetyMonitor rules), then also feeds:
  - SleepTracker  (baby on the bed -> asleep; sessions saved to the database)
  - MovementMeter (baby box movement, a hunger cue)
The newest annotated frame is kept as JPEG for the browser's live video.
Model and alarm code are not changed; this file only calls them.

Two web-app rules on top of main.py:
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
from pathlib import Path

import cv2
from ultralytics import YOLO

from alarm_logic import ALARM, OK, WARNING, Rules, SafetyMonitor
from hunger import MovementMeter
from main import FONT, LEVEL_COLOR, Beeper, classify_posture, crop, detections, draw
from sleep_routine import SleepTracker

RANK = {OK: 0, WARNING: 1, ALARM: 2}
ROOT = Path(__file__).resolve().parent.parent   # project root (the folder with runs/)


def resolve(path):
    """Weights path as given, or relative to the project root (so the app runs from any folder)."""
    p = Path(path)
    return str(p if p.exists() or p.is_absolute() else ROOT / p)


class MonitorService:
    def __init__(self, args, store):
        self.args, self.store = args, store
        self.face_model = YOLO(resolve(args.face_model))
        self.pillow_model = YOLO(resolve(args.pillow_model))
        self.posture_model = YOLO(resolve(args.posture_model))
        self.beeper = None if args.no_sound else Beeper()
        self.sleep = self._new_tracker()

        self.frame_ready = threading.Condition()
        self.jpeg = None
        self.status = {"camera_ok": False, "paused": True, "message": "monitoring starts after log in"}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._leave_request = None      # set by leave(), handled in the camera thread
        self.mute_until = 0.0           # time.monotonic() until which alarms are off

    def _new_rules(self):
        a = self.args
        return SafetyMonitor(Rules(face_missing_s=a.hold, danger_posture_s=a.hold,
                                   warning_posture_s=a.hold, pillow_s=a.pillow_hold))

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

                # ---- identical to main.py ----
                found = detections(self.face_model(frame, verbose=False)[0], a.face_conf)
                faces = [d for d in found if d[0] == "face"]
                babies = [d for d in found if d[0] == "baby"]
                pillows = detections(self.pillow_model(frame, verbose=False)[0], a.pillow_conf)
                posture_img = crop(frame, max(babies, key=lambda d: d[1])[2]) if babies else frame
                posture, _ = classify_posture(self.posture_model, posture_img, a.posture_conf) \
                    if posture_img.size else (None, 0)
                # ---- new: Leave button ----
                if self._leave_request is not None:
                    self.sleep.leave(self._leave_request)
                    self._leave_request = None
                muted = time.monotonic() < self.mute_until
                if muted:
                    monitor = None               # no alarm while muted; fresh rules afterwards
                # ---- new: only judge safety while a baby is on the bed ----
                if muted:
                    pass
                elif babies or faces:
                    if monitor is None:          # baby just (re)appeared: start with a clean history
                        monitor = self._new_rules()
                    last_baby_t = t
                elif monitor is not None and t - last_baby_t > a.absent_after:
                    monitor = None               # baby gone long enough: alarms off
                if monitor is not None:
                    level, reasons = monitor.update(t, bool(faces), posture, bool(pillows))
                    if not (babies or faces) and RANK[level] > RANK[prev_level]:
                        # Baby not seen in this frame: don't START a new alarm/warning
                        # (one already going keeps going until --absent-after runs out).
                        level, reasons = prev_level, prev_reasons
                else:
                    level, reasons = OK, []
                prev_level, prev_reasons = level, reasons
                if self.beeper:
                    (self.beeper.active.set if level == ALARM else self.beeper.active.clear)()
                # ---- new: sleep routine + movement ----
                # "On the bed" = the face/baby detector sees the baby or its face
                # (the camera is pointed at the bed).
                on_bed = bool(babies or faces)
                asleep = self.sleep.update(t, now, on_bed)
                if asleep and time.monotonic() - last_touch > 30:
                    self.store.touch_sleep(self.sleep.session_id, now)   # survives a crash/restart
                    last_touch = time.monotonic()
                best_baby = max(babies, key=lambda d: d[1])[2] if babies else None
                movement.update(t, best_baby)

                draw(frame, faces, (0, 255, 0))
                draw(frame, pillows, (0, 165, 255))
                draw(frame, babies, (255, 160, 0))
                if muted:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (128, 128, 128), -1)
                    text = f"LEAVING | alarms muted {self.mute_until - time.monotonic():.0f}s"
                elif monitor is None:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (128, 128, 128), -1)
                    text = "NO BABY | alarms paused"
                else:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), LEVEL_COLOR[level], -1)
                    text = f"{level} | posture: {posture or '-'}" + (" | " + "; ".join(reasons) if reasons else "")
                cv2.putText(frame, text, (10, 27), FONT, 0.65, (255, 255, 255), 2)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])

                move = movement.score()
                self._set_status(
                    camera_ok=True, message="", baby_present=monitor is not None, level=level,
                    muted_s=round(self.mute_until - time.monotonic()) if muted else 0, reasons=reasons, posture=posture,
                    faces=len(faces), babies=len(babies), pillows=len(pillows), on_bed=on_bed,
                    asleep=asleep, sleep_start=self.sleep.start_dt, movement=round(move, 3),
                    restless=on_bed and move >= a.restless,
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
