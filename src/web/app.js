// SafeSleep dashboard. Polls /api/status every second and /api/week every 30 s.
const $ = id => document.getElementById(id);
const post = (url, body) => fetch(url, {
  method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})
}).then(async r => {
  if (r.status === 401) location.href = "/login";
  const j = await r.json().catch(() => ({}));
  if (!r.ok) alertBox(j.error || "Something went wrong.");
  return r.ok;
});
const alertBox = msg => { console.warn(msg); window.alert(msg); };

// ---------- formatting ----------
const d = s => s ? new Date(s) : null;                       // server sends local ISO times
const hm = s => s ? d(s).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "–";
const dur = min => {
  if (min == null) return "–";
  min = Math.round(min);
  const h = Math.floor(min / 60), m = min % 60;
  return h ? `${h} h ${m} min` : `${m} min`;
};
const durShort = min => (min / 60).toFixed(1) + " h";
const localInput = date => {                                 // Date -> "YYYY-MM-DDTHH:MM"
  const p = n => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${p(date.getMonth() + 1)}-${p(date.getDate())}T${p(date.getHours())}:${p(date.getMinutes())}`;
};
function chip(el, text, tone, icon) { el.textContent = text; el.dataset.tone = tone || ""; el.dataset.icon = icon || ""; }

// ---------- live status ----------
let lastLevel = null, videoOn = false, babyLoaded = false;

async function refresh() {
  const r = await fetch("/api/status");
  if (r.status === 401) return location.href = "/login";
  const s = await r.json();
  renderMonitor(s.monitor);
  renderBaby(s.baby);
  renderSleep(s.sleep, s.now, s.monitor);
  renderHunger(s.hunger);
}

function renderMonitor(m) {
  const st = $("status");
  if (!m.camera_ok) {
    st.dataset.level = "OFF";
    $("status-icon").textContent = "○";
    $("status-label").textContent = m.paused ? "Monitoring paused" : "Camera offline";
    $("status-reasons").textContent = m.message || "";
    $("video-msg").hidden = false;
    $("video-msg").textContent = m.message || "No video";
    if (videoOn) { $("video").removeAttribute("src"); videoOn = false; }
    beep(false);
    return;
  }
  $("video-msg").hidden = true;
  if (!videoOn) { $("video").src = "/video.mjpg?" + Date.now(); videoOn = true; }
  if (m.muted_s > 0) {                      // Leave button pressed
    st.dataset.level = "OFF";
    $("status-icon").textContent = "⏸";
    $("status-label").textContent = `Leaving: alarms muted ${m.muted_s} s`;
    $("status-reasons").textContent = "";
  } else if (!m.baby_present) {             // no baby detected: alarm rules are off
    st.dataset.level = "OFF";
    $("status-icon").textContent = "○";
    $("status-label").textContent = "No baby detected";
    $("status-reasons").textContent = "alarms start once the baby is on the bed";
  } else {
    st.dataset.level = m.level;
    $("status-icon").textContent = {OK: "✔", WARNING: "▲", ALARM: "✖"}[m.level];
    $("status-label").textContent = m.level;
    $("status-reasons").textContent = (m.reasons || []).join(" · ");
  }
  $("det").innerHTML = [
    `posture: ${m.posture || "–"}`, `face: ${m.faces}`, `baby: ${m.babies}`, `objects: ${m.objects}`,
    m.on_bed ? "on bed" : "not on bed", `movement: ${m.movement}${m.restless ? " (restless)" : ""}`,
    `${m.process_ms} ms/frame`
  ].map(t => `<span>${t}</span>`).join("");
  beep(m.level === "ALARM");
  if (m.level !== lastLevel && m.level === "ALARM" && "Notification" in window && Notification.permission === "granted")
    new Notification("SafeSleep ALARM", {body: (m.reasons || []).join(", ")});
  lastLevel = m.level;
}

// Browser beep while ALARM (browsers allow sound only after one click on the page).
let audio = null, beepTimer = null;
function beep(on) {
  if (!on || !$("sound").checked) { clearInterval(beepTimer); beepTimer = null; return; }
  if (beepTimer) return;
  const once = () => {
    try {
      audio = audio || new AudioContext();
      const o = audio.createOscillator(), g = audio.createGain();
      o.frequency.value = 1000; g.gain.value = 0.2;
      o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + 0.3);
    } catch (e) { /* no audio yet */ }
  };
  once(); beepTimer = setInterval(once, 1000);
}
document.addEventListener("click", () => {
  if (audio) audio.resume();
  if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
}, {once: true});

// ---------- baby ----------
function renderBaby(b) {
  if (!b) {
    $("baby-summary").textContent = "No profile yet. Add the baby's name and age.";
    if (!babyLoaded) { $("baby-form").hidden = false; babyLoaded = true; }
    return;
  }
  $("baby-summary").textContent = `${b.name}, ${b.age_text} old (born ${b.birth_date})`;
  if (!babyLoaded) {
    const f = $("baby-form");
    f.name.value = b.name; f.birth_date.value = b.birth_date; babyLoaded = true;
  }
}
$("edit-baby").onclick = () => { $("baby-form").hidden = !$("baby-form").hidden; };
$("baby-form").onsubmit = async e => {
  e.preventDefault();
  const f = e.target, body = {name: f.name.value};
  if (f.birth_date.value) body.birth_date = f.birth_date.value;
  else if (f.age_months.value) body.age_months = f.age_months.value;
  else return alertBox("Enter a birth date or an age in months.");
  if (await post("/api/baby", body)) { f.hidden = true; babyLoaded = false; refresh(); loadWeek(); }
};

// ---------- sleep ----------
function renderSleep(s, now, m) {
  if (!s) return;
  $("sleep-guide").textContent = `Guide for ${s.band}: ${s.naps_per_day[0]}–${s.naps_per_day[1]} naps a day, ` +
    `${s.total_hours[0]}–${s.total_hours[1]} h total sleep in 24 h. ${s.note}`;
  const prog = $("sleep-progress");
  if (s.asleep && s.start) {
    chip($("sleep-chip"), "Asleep", "good", "☾");
    $("sleep-main").textContent = `Asleep since ${hm(s.start)} · ${dur(s.elapsed_min)}`;
    const kind = s.kind === "night" ? "night sleep" : "nap";
    $("sleep-detail").textContent = `Expected ${kind}: ${dur(s.min_minutes)}–${dur(s.max_minutes)}, ` +
      `so likely awake between ${hm(s.wake_from)} and ${hm(s.wake_to)}.` +
      (m && m.camera_ok && !m.on_bed ? " Baby not seen right now: the sleep ends if they stay away 5 min." : "");
    // progress scale: 0 .. 1.15 x the longest expected sleep
    const scale = Math.max(s.max_minutes * 1.15, s.elapsed_min);
    prog.hidden = false;
    $("sleep-range").style.left = (s.min_minutes / scale * 100) + "%";
    $("sleep-range").style.width = ((s.max_minutes - s.min_minutes) / scale * 100) + "%";
    $("sleep-bar").style.width = Math.min(100, s.elapsed_min / scale * 100) + "%";
  } else {
    chip($("sleep-chip"), "Awake", "", "☀");
    prog.hidden = true;
    $("sleep-main").textContent = s.last_wake ? `Awake since ${hm(s.last_wake)}` : "Awake (no sleep logged yet)";
    $("sleep-detail").textContent = s.next_sleep_from
      ? `Next sleep likely between ${hm(s.next_sleep_from)} and ${hm(s.next_sleep_to)} (awake time for this age).`
      : "Sleep starts counting once the baby has been on the bed for a minute.";
  }
}

// ---------- hunger ----------
function renderHunger(h) {
  if (!h) { $("hunger-main").textContent = "Set the baby's age first."; return; }
  const tone = {fed: "good", soon: "warn", hungry: "bad", unknown: ""}[h.level];
  const icon = {fed: "✔", soon: "◔", hungry: "!", unknown: "?"}[h.level];
  chip($("hunger-chip"), h.label, tone, icon);
  const [lo, hi] = h.interval_hours;
  if (h.level === "unknown") {
    $("hunger-main").textContent = "Log a feeding to start the hunger estimate.";
    $("hunger-detail").textContent = `Usual for ${h.band}: every ${lo}–${hi} h.`;
  } else {
    $("hunger-main").textContent = `Last fed ${dur(h.minutes_since_feed)} ago`;
    $("hunger-detail").textContent = `Usual for ${h.band}: every ${lo}–${hi} h, so next feed around ` +
      `${hm(h.next_feed_from)}–${hm(h.next_feed_to)}.`;
  }
  $("hunger-cues").textContent = h.cues.length ? "Camera cues: " + h.cues.join(", ") : "";
  $("feed-list").innerHTML = h.recent.map(f =>
    `<li><span>Fed ${new Date(f.time).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"})}</span>` +
    `<button class="link" data-feed="${f.id}">remove</button></li>`).join("");
}
$("fed-now").onclick = async () => { if (await post("/api/feed", {})) refresh(); };
$("feed-form").onsubmit = async e => {
  e.preventDefault();
  if (!e.target.time.value) return alertBox("Pick a time, or press Fed now.");
  if (await post("/api/feed", {time: e.target.time.value})) { e.target.reset(); refresh(); }
};
$("feed-list").onclick = async e => {
  const id = e.target.dataset.feed;
  if (id && await post("/api/feed/delete", {id})) refresh();
};

// ---------- week ----------
let week = null, selectedDay = null;
async function loadWeek() {
  const r = await fetch("/api/week");
  if (!r.ok) return;
  week = await r.json();
  renderWeek();
}
function renderWeek() {
  const rec = week.recommended_hours;
  $("week-rec").textContent = rec ? `Guide: ${rec[0]}–${rec[1]} h per day` : "";
  $("week").innerHTML = week.days.map((day, i) => {
    const label = new Date(day.date + "T00:00").toLocaleDateString([], {weekday: "short", day: "numeric"});
    const segs = day.segments.map(s =>
      `<div class="seg ${s.source === "manual" ? "manual" : "camera"} ${s.open ? "open" : ""}" data-day="${i}" ` +
      `data-start="${s.start}" data-end="${s.end || ""}" data-min="${s.to_min - s.from_min}" ` +
      `style="left:${s.from_min / 14.4}%;width:${(s.to_min - s.from_min) / 14.4}%"></div>`).join("");
    return `<div class="day ${selectedDay === i ? "selected" : ""}" data-day="${i}" role="row">` +
      `<span class="label" role="cell">${label}</span><div class="track" role="cell">${segs}</div>` +
      `<span class="stats" role="cell">${day.count}× · ${durShort(day.total_min)}</span></div>`;
  }).join("");
  renderDayDetail();
}
function renderDayDetail() {
  if (selectedDay == null || !week) { $("day-detail").innerHTML = '<p class="muted">Click a day to see or remove its sleeps.</p>'; return; }
  const day = week.days[selectedDay];
  const ids = new Set();
  const rows = day.segments.filter(s => !ids.has(s.id) && ids.add(s.id)).map(s =>
    `<tr><td>${hm(s.start)}</td><td>${s.end ? hm(s.end) : "now"}</td>` +
    `<td>${s.end ? dur((d(s.end) - d(s.start)) / 60000) : "sleeping"}</td><td>${s.source}</td>` +
    `<td>${s.open ? "" : `<button class="link" data-sleep="${s.id}">remove</button>`}</td></tr>`).join("");
  $("day-detail").innerHTML = rows
    ? `<table><tr><th>Start</th><th>End</th><th>Length</th><th>Source</th><th></th></tr>${rows}</table>`
    : '<p class="muted">No sleep logged this day.</p>';
}
$("week").onclick = e => {
  const row = e.target.closest(".day");
  if (row) { selectedDay = +row.dataset.day; renderWeek(); }
};
$("day-detail").onclick = async e => {
  const id = e.target.dataset.sleep;
  if (id && confirm("Remove this sleep from the log?") && await post("/api/sleep/delete", {id})) loadWeek();
};
// hover tooltip on sleep blocks
$("week").onmousemove = e => {
  const seg = e.target.closest(".seg"), tip = $("tooltip");
  if (!seg) { tip.hidden = true; return; }
  tip.textContent = `${hm(seg.dataset.start)} – ${seg.dataset.end ? hm(seg.dataset.end) : "now"} · ${dur(+seg.dataset.min)}`;
  const box = $("week-card").getBoundingClientRect();
  tip.style.left = (e.clientX - box.left + 12) + "px";
  tip.style.top = (e.clientY - box.top - 30) + "px";
  tip.hidden = false;
};
$("week").onmouseleave = () => { $("tooltip").hidden = true; };
$("sleep-form").onsubmit = async e => {
  e.preventDefault();
  const f = e.target;
  if (await post("/api/sleep", {start: f.start.value, end: f.end.value})) { f.reset(); loadWeek(); }
};

// ---------- leave ----------
$("leave").onclick = async () => { if (await post("/api/leave", {})) { beep(false); refresh(); loadWeek(); } };

// ---------- accounts ----------
$("user-form").onsubmit = async e => {
  e.preventDefault();
  const f = e.target;
  if (await post("/api/register", {username: f.username.value, password: f.password.value})) {
    f.reset(); alertBox("Account added.");
  }
};
$("logout").onclick = async () => { await post("/api/logout"); location.href = "/login"; };

// ---------- start ----------
fetch("/api/me").then(r => r.ok ? r.json() : null).then(u => { if (u) $("who").textContent = u.username; });
$("feed-form").time.value = "";
refresh(); loadWeek();
setInterval(refresh, 1000);
setInterval(loadWeek, 30000);
