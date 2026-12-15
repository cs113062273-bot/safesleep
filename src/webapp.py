"""SafeSleep parent web app.

Run from the project root:
    .venv\\Scripts\\activate
    python src/webapp.py                         # webcam 0, http://127.0.0.1:8000
    python src/webapp.py --source video.mp4 --loop --no-sound
    python src/webapp.py --host 0.0.0.0          # open from a phone on the same Wi-Fi

Monitoring (camera, alarm, beep) starts only after a parent logs in and
stops when they log out. Alarms are only checked while a baby is detected.

Pages: login, then a dashboard with the baby profile, sleep routine,
hunger estimate, 7-day sleep log (left) and the live monitor (right).
Uses only the Python standard library on top of what main.py already needs
(ultralytics, opencv), so nothing new has to be installed.
"""
import argparse
import json
import mimetypes
import sys
from datetime import date, datetime, timedelta
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hunger import estimate_hunger
from sleep_routine import age_in_months, band_for_age, estimate_sleep, next_sleep_window
from web_store import Store, iso

WEB_DIR = Path(__file__).resolve().parent / "web"
ROOT = Path(__file__).resolve().parent.parent
COOKIE = "safesleep_session"

store = None      # set in main()
service = None    # MonitorService, set in main()


def jdt(dt):
    return iso(dt) if dt else None


def age_text(months):
    months += 0.05          # 6.97 months (from "7 months" typed in) shows as 7
    if months < 1:
        return f"{int(months * 30.44)} days"
    if months < 24:
        return f"{int(months)} months"
    return f"{int(months // 12)} years {int(months % 12)} months"


# ---------------------------------------------------------------- dashboard data
def args_leave_mute():
    return round(service.args.leave_mute) if service else 0


def ensure_monitoring():
    """Start camera + alarm logic once a logged-in parent is using the site."""
    if service and not service.running:
        service.start()


def build_status():
    now = datetime.now()
    mon = dict(service.status) if service else {"camera_ok": False, "message": "monitor not running"}
    baby = store.get_baby()
    out = {"now": jdt(now), "monitor": {k: (jdt(v) if isinstance(v, datetime) else v) for k, v in mon.items()},
           "baby": None, "sleep": None, "hunger": None}
    if not baby:
        return out
    months = age_in_months(baby["birth_date"], now.date())
    band = band_for_age(months)
    out["baby"] = {"name": baby["name"], "birth_date": baby["birth_date"].isoformat(),
                   "age_months": round(months, 1), "age_text": age_text(months)}

    last = store.last_finished_sleep()
    woke_at = last["end"] if last else None
    if woke_at and now - woke_at > timedelta(hours=12):
        woke_at = None      # too old to say anything useful about the next sleep
    sleep = {"asleep": bool(mon.get("asleep")), "band": band.label, "note": band.note,
             "naps_per_day": band.naps_per_day, "total_hours": band.total_hours,
             "last_wake": jdt(woke_at)}
    if sleep["asleep"] and mon.get("sleep_start"):
        start = mon["sleep_start"]
        est = estimate_sleep(months, start)
        sleep.update(start=jdt(start), elapsed_min=round((now - start).total_seconds() / 60),
                     kind=est["kind"], min_minutes=est["min_minutes"], max_minutes=est["max_minutes"],
                     typical_minutes=est["typical_minutes"],
                     wake_from=jdt(start + timedelta(minutes=est["min_minutes"])),
                     wake_to=jdt(start + timedelta(minutes=est["max_minutes"])))
    elif woke_at:
        lo, hi = next_sleep_window(months, woke_at)
        sleep.update(next_sleep_from=jdt(lo), next_sleep_to=jdt(hi))
    out["sleep"] = sleep

    feeds = store.recent_feeds(5)
    h = estimate_hunger(months, feeds[0]["time"] if feeds else None, now,
                        woke_at=woke_at, restless=bool(mon.get("restless")))
    h["next_feed_from"], h["next_feed_to"] = jdt(h["next_feed_from"]), jdt(h["next_feed_to"])
    h["recent"] = [{"id": f["id"], "time": jdt(f["time"]), "note": f["note"]} for f in feeds]
    out["hunger"] = h
    return out


def build_week():
    """Last 7 days (oldest first). A sleep that crosses midnight is split for the
    timeline; it counts once, on the day it started."""
    now = datetime.now()
    today = now.date()
    first = datetime.combine(today - timedelta(days=6), datetime.min.time())
    days = []
    for i in range(7):
        d0 = first + timedelta(days=i)
        days.append({"date": d0.date().isoformat(), "count": 0, "total_min": 0, "segments": []})
    for s in store.sleeps_since(first):
        end = s["end"] or now
        if s["start"] >= first:
            days[(s["start"].date() - first.date()).days]["count"] += 1
        for day in days:
            d0 = datetime.fromisoformat(day["date"])
            a, b = max(s["start"], d0), min(end, d0 + timedelta(days=1))
            if b > a:
                m0, m1 = (a - d0).total_seconds() / 60, (b - d0).total_seconds() / 60
                day["total_min"] += round(m1 - m0)
                day["segments"].append({"id": s["id"], "from_min": round(m0, 1), "to_min": round(m1, 1),
                                        "start": jdt(s["start"]), "end": jdt(s["end"]),
                                        "source": s["source"], "open": s["end"] is None})
    baby = store.get_baby()
    rec = band_for_age(age_in_months(baby["birth_date"])) if baby else None
    return {"days": days, "recommended_hours": rec.total_hours if rec else None,
            "naps_per_day": rec.naps_per_day if rec else None}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "SafeSleep"

    def log_message(self, fmt, *args):     # keep the console for alarm prints
        pass

    # ----- helpers -----
    def _token(self):
        c = cookies.SimpleCookie(self.headers.get("Cookie", ""))
        return c[COOKIE].value if COOKIE in c else None

    def _user(self):
        return store.session_user(self._token())

    def _send(self, code, body=b"", ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, where):
        self.send_response(302)
        self.send_header("Location", where)
        self.end_headers()

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    def _static(self, name):
        p = (WEB_DIR / name).resolve()
        if WEB_DIR not in p.parents or not p.is_file():
            return self._send(404, {"error": "not found"})
        self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    def _login_cookie(self, user_id):
        token = store.new_session(user_id)
        return {"Set-Cookie": f"{COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={14 * 86400}"}

    # ----- GET -----
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/login":
            return self._static("login.html")
        if path.startswith("/static/"):
            return self._static(path[len("/static/"):])
        if path == "/api/setup":                      # is this the first run?
            return self._send(200, {"needs_account": store.user_count() == 0})

        user = self._user()
        if not user:
            return self._redirect("/login") if not path.startswith(("/api/", "/video")) \
                else self._send(401, {"error": "login required"})
        if path == "/":
            return self._static("index.html")
        if path == "/api/me":
            return self._send(200, {"username": user["username"]})
        if path == "/api/status":
            ensure_monitoring()      # a logged-in dashboard is open (also after a server restart)
            return self._send(200, build_status())
        if path == "/api/week":
            return self._send(200, build_week())
        if path == "/video.mjpg":
            return self._stream()
        self._send(404, {"error": "not found"})

    def _stream(self):
        """Live video as MJPEG: the browser shows it in a plain <img>."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        if not service:
            return
        try:
            while True:
                jpg = service.wait_frame(last)
                if jpg is None or jpg is last:
                    if not service.status.get("camera_ok"):
                        return
                    continue
                last = jpg
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    # ----- POST -----
    def do_POST(self):
        path = self.path.split("?")[0]
        body = self._json_body()

        if path == "/api/login":
            uid = store.check_login(str(body.get("username", "")).strip(), str(body.get("password", "")))
            if not uid:
                return self._send(401, {"error": "Wrong username or password."})
            ensure_monitoring()
            return self._send(200, {"ok": True}, headers=self._login_cookie(uid))

        user = self._user()
        if path == "/api/register":
            # First account: anyone (first run). More accounts: only a logged-in parent can add them.
            if store.user_count() > 0 and not user:
                return self._send(403, {"error": "Ask a logged-in parent to add your account."})
            name, pw = str(body.get("username", "")).strip(), str(body.get("password", ""))
            if len(name) < 3 or len(pw) < 6:
                return self._send(400, {"error": "Username needs 3+ characters, password 6+."})
            uid = store.add_user(name, pw)
            if not uid:
                return self._send(400, {"error": "That username is taken."})
            headers = None if user else self._login_cookie(uid)
            ensure_monitoring()
            return self._send(200, {"ok": True}, headers=headers)

        if not user:
            return self._send(401, {"error": "login required"})

        try:
            if path == "/api/logout":
                store.end_session(self._token())
                if service:
                    service.stop()   # nobody watching: camera, alarm and beep off
                return self._send(200, {"ok": True},
                                  headers={"Set-Cookie": f"{COOKIE}=; Path=/; Max-Age=0"})
            if path == "/api/leave":
                if not service or not service.running:
                    return self._send(400, {"error": "Monitoring is not running."})
                service.leave()
                return self._send(200, {"ok": True, "muted_s": args_leave_mute()})
            if path == "/api/baby":
                name = str(body.get("name", "")).strip() or "Baby"
                if body.get("birth_date"):
                    birth = date.fromisoformat(body["birth_date"])
                else:   # age in months given instead of a birth date
                    birth = date.today() - timedelta(days=round(float(body["age_months"]) * 30.44))
                if birth > date.today():
                    return self._send(400, {"error": "Birth date is in the future."})
                store.set_baby(name, birth)
                return self._send(200, {"ok": True})
            if path == "/api/feed":
                when = datetime.fromisoformat(body["time"]) if body.get("time") else datetime.now()
                store.add_feed(when, str(body.get("note", ""))[:200])
                return self._send(200, {"ok": True})
            if path == "/api/feed/delete":
                store.delete_feed(int(body["id"]))
                return self._send(200, {"ok": True})
            if path == "/api/sleep":
                start, end = datetime.fromisoformat(body["start"]), datetime.fromisoformat(body["end"])
                if end <= start:
                    return self._send(400, {"error": "End must be after start."})
                store.add_sleep(start, end)
                return self._send(200, {"ok": True})
            if path == "/api/sleep/delete":
                store.delete_sleep(int(body["id"]))
                return self._send(200, {"ok": True})
        except (KeyError, ValueError, TypeError) as e:
            return self._send(400, {"error": f"Bad input: {e}"})
        self._send(404, {"error": "not found"})


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="SafeSleep parent web app")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow phones on the same network")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", default=str(ROOT / "webdata" / "safesleep.db"))
    # Same model/alarm options and defaults as main.py
    ap.add_argument("--source", default="0", help="camera index (e.g. 0) or path to a video file")
    ap.add_argument("--face-model", default="runs/detect/model/face_baby_det_v5/weights/best.pt")  # v5: colour + IR + dark/blurry IR
    ap.add_argument("--pillow-model", default="runs/detect/model/pillow/weights/best.pt")
    ap.add_argument("--posture-model", default="runs/classify/model/posture_test_model/weights/best.pt")
    ap.add_argument("--face-conf", type=float, default=0.25)
    ap.add_argument("--pillow-conf", type=float, default=0.30)
    ap.add_argument("--posture-conf", type=float, default=0.60)
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--pillow-hold", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--no-sound", action="store_true", help="no beep on this computer (the browser can still beep)")
    ap.add_argument("--leave-mute", type=float, default=60,
                    help="seconds the Leave button mutes alarms while taking the baby out")
    ap.add_argument("--absent-after", type=float, default=10,
                    help="seconds without any baby/face detection before alarms switch off")
    # Video file options
    ap.add_argument("--loop", action="store_true", help="repeat a video file")
    ap.add_argument("--fast", action="store_true", help="process a video file as fast as possible")
    # Sleep / hunger tuning
    ap.add_argument("--sleep-after", type=float, default=60, help="seconds on the bed before counting as asleep")
    ap.add_argument("--wake-after", type=float, default=300,
                    help="seconds without the baby before the sleep ends (it ends at the last sighting)")
    ap.add_argument("--min-sleep", type=float, default=120, help="shorter sleeps are not logged (seconds)")
    ap.add_argument("--restless", type=float, default=0.15,
                    help="movement score that counts as restless (shown on the dashboard to help tune)")
    ap.add_argument("--no-camera", action="store_true", help="run the website without camera/models")
    return ap.parse_args(argv)


def main(argv=None):
    global store, service
    args = parse_args(argv)
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    store = Store(args.db)
    if not args.no_camera:
        from monitor_service import MonitorService   # imports ultralytics; skipped with --no-camera
        print("Loading models...")
        service = MonitorService(args, store)   # loads models only; starts after a parent logs in
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print(f"SafeSleep web app: http://{shown}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if service:
            service.stop()
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
