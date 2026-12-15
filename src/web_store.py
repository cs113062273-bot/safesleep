"""SQLite storage for the SafeSleep web app (Python standard library only).

Tables: users, sessions (login cookies), baby (one profile), sleeps, feeds.
Times are stored as local ISO strings ("2026-12-12T09:30:00").
The database file lives in webdata/ (not in data/, which holds training data).
"""
import hashlib
import hmac
import secrets
import sqlite3
import threading
from datetime import date, datetime, timedelta

SESSION_DAYS = 14

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
    salt TEXT NOT NULL, pw_hash TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS baby (
    id INTEGER PRIMARY KEY CHECK (id = 1), name TEXT NOT NULL, birth_date TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sleeps (
    id INTEGER PRIMARY KEY, start TEXT NOT NULL, end TEXT,
    last_seen TEXT, source TEXT NOT NULL DEFAULT 'camera');
CREATE TABLE IF NOT EXISTS feeds (
    id INTEGER PRIMARY KEY, time TEXT NOT NULL, note TEXT NOT NULL DEFAULT '');
"""


def iso(dt):
    return dt.replace(microsecond=0).isoformat()


def parse(s):
    return datetime.fromisoformat(s) if s else None


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()   # one connection shared by server + camera threads
        with self.lock:
            self.db.executescript(SCHEMA)
            # A sleep still open from a previous run (server stopped mid-sleep)
            # is closed at the last time the camera saw it.
            self.db.execute("UPDATE sleeps SET end = COALESCE(last_seen, start) WHERE end IS NULL")
            self.db.commit()

    def _q(self, sql, args=(), one=False, commit=False):
        with self.lock:
            cur = self.db.execute(sql, args)
            if commit:
                self.db.commit()
                return cur.lastrowid
            rows = cur.fetchall()
        return (rows[0] if rows else None) if one else rows

    # ---------- users / login ----------
    def user_count(self):
        return self._q("SELECT COUNT(*) AS n FROM users", one=True)["n"]

    def add_user(self, username, password):
        salt = secrets.token_hex(16)
        try:
            return self._q("INSERT INTO users (username, salt, pw_hash, created) VALUES (?,?,?,?)",
                           (username, salt, _hash(password, salt), iso(datetime.now())), commit=True)
        except sqlite3.IntegrityError:
            return None

    def check_login(self, username, password):
        row = self._q("SELECT * FROM users WHERE username = ?", (username,), one=True)
        if row and hmac.compare_digest(row["pw_hash"], _hash(password, row["salt"])):
            return row["id"]
        return None

    def new_session(self, user_id):
        token = secrets.token_urlsafe(32)
        self._q("INSERT INTO sessions VALUES (?,?,?)",
                (token, user_id, iso(datetime.now() + timedelta(days=SESSION_DAYS))), commit=True)
        return token

    def session_user(self, token):
        if not token:
            return None
        row = self._q("SELECT u.id, u.username, s.expires FROM sessions s JOIN users u ON u.id = s.user_id "
                      "WHERE s.token = ?", (token,), one=True)
        if row and parse(row["expires"]) > datetime.now():
            return {"id": row["id"], "username": row["username"]}
        return None

    def end_session(self, token):
        self._q("DELETE FROM sessions WHERE token = ?", (token,), commit=True)

    # ---------- baby ----------
    def get_baby(self):
        row = self._q("SELECT name, birth_date FROM baby WHERE id = 1", one=True)
        return {"name": row["name"], "birth_date": date.fromisoformat(row["birth_date"])} if row else None

    def set_baby(self, name, birth_date):
        self._q("INSERT INTO baby (id, name, birth_date) VALUES (1, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name = excluded.name, birth_date = excluded.birth_date",
                (name, birth_date.isoformat()), commit=True)

    # ---------- sleeps ----------
    def start_sleep(self, start):
        return self._q("INSERT INTO sleeps (start, last_seen, source) VALUES (?, ?, 'camera')",
                       (iso(start), iso(start)), commit=True)

    def touch_sleep(self, sleep_id, now):
        self._q("UPDATE sleeps SET last_seen = ? WHERE id = ?", (iso(now), sleep_id), commit=True)

    def end_sleep(self, sleep_id, end, keep=True):
        if keep:
            self._q("UPDATE sleeps SET end = ?, last_seen = ? WHERE id = ?", (iso(end), iso(end), sleep_id), commit=True)
        else:
            self.delete_sleep(sleep_id)

    def add_sleep(self, start, end, source="manual"):
        return self._q("INSERT INTO sleeps (start, end, last_seen, source) VALUES (?,?,?,?)",
                       (iso(start), iso(end), iso(end), source), commit=True)

    def delete_sleep(self, sleep_id):
        self._q("DELETE FROM sleeps WHERE id = ?", (sleep_id,), commit=True)

    def sleeps_since(self, since):
        """Sleeps that end after `since` (open sleeps included, end=None)."""
        rows = self._q("SELECT * FROM sleeps WHERE end IS NULL OR end > ? ORDER BY start", (iso(since),))
        return [{"id": r["id"], "start": parse(r["start"]), "end": parse(r["end"]), "source": r["source"]}
                for r in rows]

    def last_finished_sleep(self):
        r = self._q("SELECT * FROM sleeps WHERE end IS NOT NULL ORDER BY end DESC LIMIT 1", one=True)
        return {"start": parse(r["start"]), "end": parse(r["end"])} if r else None

    # ---------- feeds ----------
    def add_feed(self, when, note=""):
        return self._q("INSERT INTO feeds (time, note) VALUES (?, ?)", (iso(when), note), commit=True)

    def delete_feed(self, feed_id):
        self._q("DELETE FROM feeds WHERE id = ?", (feed_id,), commit=True)

    def recent_feeds(self, limit=10):
        rows = self._q("SELECT * FROM feeds ORDER BY time DESC LIMIT ?", (limit,))
        return [{"id": r["id"], "time": parse(r["time"]), "note": r["note"]} for r in rows]
