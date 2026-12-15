# SafeSleep web app

A parent website on top of the existing monitor. Log in, keep the baby's profile, and watch the live camera with the same warnings as `src/main.py`. It adds a sleep routine (7-day log plus age-based estimates) and a hunger estimate.

The models, `main.py` and `alarm_logic.py` are unchanged. The web app imports the helper functions from `main.py` and runs the same pipeline per frame, with the same `SafetyMonitor` rules.

## Run

Run these from the project root. Nothing new needs installing, because the app only uses the Python standard library plus what `main.py` already needs.

```powershell
.venv\Scripts\activate
python src/webapp.py                                    # webcam 0
python src/webapp.py --source path\to\video.mp4 --loop  # a video file, repeated
python src/webapp.py --host 0.0.0.0                     # open it from a phone on the same Wi-Fi
python src/webapp.py --no-camera                        # website only, no models (for UI work)
```

Then open http://127.0.0.1:8000. The first visit asks you to create the parent account. More parents can be added from the dashboard once you're logged in.

The models load when the server starts, but the camera, the alarm logic and the beep only start once a parent logs in. Logging out stops them again.

With `--host 0.0.0.0`, use `http://<this PC's IP>:8000` on the phone (find the IP with `ipconfig`). Windows may ask you to allow Python through the firewall.

Self-tests that need no camera or models:

```powershell
python src/sleep_routine.py
python src/hunger.py
python src/alarm_logic.py
```

## Options

The model and alarm flags are the same as in `main.py`: `--source`, `--face-model`, `--pillow-model`, `--posture-model`, `--face-conf`, `--pillow-conf`, `--posture-conf`, `--hold`, `--pillow-hold`, `--stride`, `--no-sound`.

| Flag | Default | Meaning |
|---|---|---|
| `--port` | 8000 | Web port |
| `--leave-mute` | 60 | Seconds the Leave button mutes alarms |
| `--absent-after` | 10 | Seconds with no baby or face detected before alarms switch off |
| `--loop` / `--fast` | off | Repeat a video file / process it faster than real time |
| `--sleep-after` | 60 | Seconds on the bed before the baby counts as asleep |
| `--wake-after` | 300 | Seconds without the baby before the sleep ends (it ends at the last sighting) |
| `--min-sleep` | 120 | Shorter sleeps are not saved (seconds) |
| `--restless` | 0.15 | Movement score that counts as restless (tune it with the live "movement" value) |
| `--db` | `webdata/safesleep.db` | Database file (accounts, profile, sleeps, feeds) |

For a quick demo with a short video, use `--sleep-after 5 --wake-after 10 --min-sleep 5`.

## How the features work

**Warnings.** These are the same rules as `main.py`: no face or a dangerous posture for `--hold` s raises ALARM, and a warning posture or a pillow raises WARNING. Unlike `main.py`, the rules are only checked while a baby is detected (the baby box or its face). Before that, the banner says "No baby detected" and nothing beeps. When the baby reappears the rules start with a clean history. While no baby is seen in a frame, no new alarm starts, but one already going keeps going until the baby has been gone for `--absent-after` s. The banner above the video shows the level and the reasons. The PC beeps on ALARM unless you pass `--no-sound`, and the browser beeps too (tick box under the video). Browsers only allow sound after one click on the page.

**Leave button.** Press **Leaving with baby** (under the video) before you lift the baby out. For 60 s (`--leave-mute`) there's no alarm and no beep, on the PC or in the browser, and the banner counts down. Each press starts a fresh 60 s. The current sleep ends at the moment you press, instead of 5 minutes later. When the mute runs out, alarms only come back once a baby is detected again, so an empty bed stays quiet.

**Sleep.** The baby counts as asleep when the face/baby detector sees the baby (or its face) on the bed for 80% of the last `--sleep-after` seconds. They count as awake once the detector hasn't seen them for 5 minutes (`--wake-after`). The sleep then ends at the moment the baby was last seen, not when the 5 minutes ran out, and goes into the weekly log. A shorter absence, say 4 minutes, doesn't split the sleep. Each sleep is saved with its start and end, and a sleep still open when the app stops is closed at the last time the camera saw it.

While the baby is asleep, the page shows the expected length, taken from *The New Parent's Guide to Naps* (Brightest Beginning):

| Age | Nap length | Awake between sleeps | Total in 24 h |
|---|---|---|---|
| 0–3 months | 20 min to a few hours (irregular) | 45 min–2 h | 14–17 h |
| 3–6 months | 30–45 min | 2–2.5 h | 12–15 h |
| 6–9 months | 1–2 h | 2–4 h | 12–15 h |
| 9–12 months | 1–2 h | 2–4 h | 12–15 h |
| 12–18 months | 1–3 h | 2–6 h | 12–15 h |
| 18 months and up | 1.5–3 h | 4–6 h | 12–15 h |

A sleep that starts between 18:00 and 06:00 counts as night sleep. The guide gives no night length, so it is estimated as total sleep minus the usual naps, ±1 h. Newborns get the nap range day and night, since they sleep on demand. When the baby is awake, the page shows when the next sleep is likely, based on the awake time for their age.

The 7-day log shows a 24-hour timeline per day, with how many sleeps and how many hours. Click a day to see or remove its sleeps. Sleeps the camera missed can be added by hand.

**Hunger.** None of the models can see hunger: there's no audio, and no "crying" or "hand to mouth" class. So hunger is an estimate:

1. Parents press **Fed now**, or log a feed at a time. The page compares the time since the last feed with the usual interval for the baby's age (AAP / CDC guidance): newborn every 2–3 h, 1–4 months every 3–4 h, 4–12 months every 4–5 h, toddlers every 2.5–3.5 h (meals and snacks). That gives *Fed recently*, *Getting hungry* or *Likely hungry*, plus the next feed window.
2. Two camera cues raise the estimate one level: the baby **just woke up** (in the last 15 min), or is **restless** (the baby box keeps moving). Cues only count once the baby is at least 75% of the way to the next usual feed, so movement right after a meal doesn't say "hungry".

## Files

| File | Role |
|---|---|
| `src/webapp.py` | Web server, login, JSON API, MJPEG video stream |
| `src/monitor_service.py` | Camera + models in a background thread (same pipeline as `main.py`) |
| `src/sleep_routine.py` | Age table from the nap guide, `SleepTracker` (on bed = asleep) |
| `src/hunger.py` | Feeding intervals, hunger estimate, movement meter |
| `src/web_store.py` | SQLite database (users, sessions, baby, sleeps, feeds) |
| `src/web/` | Pages: `login.html`, `index.html`, `app.js`, `style.css` |
| `webdata/` | Database, created on first run. It's in `.gitignore` because it holds password hashes and the baby's data. |

## Known limits

- With no baby detected, there's no alarm. If a blanket covers the whole baby so the detector loses both the body and the face, the alarm stops after `--absent-after` s. That's the trade-off of only alarming once a baby is detected. `main.py` itself still alarms on an empty bed.
- "On the bed" means "the detector sees the baby", so the camera must only see the bed. The face/baby model is still uncertain (10 validation images), so a missed detection can split one sleep into two, and the 60 s smoothing only partly hides this.
- The restless threshold is a first guess. Watch the "movement" value on a calm and on a wriggling baby, then set `--restless`.
- Passwords are hashed (PBKDF2), but the site is plain HTTP. Keep it on your home network.
