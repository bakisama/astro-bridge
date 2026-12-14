#!/usr/bin/env python3
"""Astro bridge: one local server owns the Canon 550D via gphoto2 and shows everything live.

Run:  python3 -I bridge.py            (this Mac only, http://127.0.0.1:8765)
      python3 -I bridge.py --lan      (also phone on home Wi-Fi; link with token printed at start)

Features: on-demand live view + 5x/10x zoom + focus meter (HFR), shot sequences with Bulb
(> 30 s) and battery guard, mixed exposure/ISO brackets, dark frames, live stacking, meteor
detector, exposure advice + histogram, lens auto-detect, star labels, red night mode.
"""
import http.server, socketserver, subprocess, threading, time, os, glob, sys, json, queue, secrets, shutil, socket
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # run with python3 -I
import astro, solve

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.join(HERE, "captures")      # display JPEGs
RAW = os.path.join(CAP, "raw")            # downloaded CR2s
MET = os.path.join(HERE, "meteors")
DRK = os.path.join(HERE, "darks")
TMP = os.path.join(HERE, ".tmp")
LOG = os.path.join(HERE, "activity.log")
for d in (CAP, RAW, MET, DRK, TMP):
    os.makedirs(d, exist_ok=True)
PORT = 8765
LAN = "--lan" in sys.argv
TOKEN_FILE = os.path.join(HERE, ".token")
TOKEN = open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else secrets.token_urlsafe(12)
open(TOKEN_FILE, "w").write(TOKEN)

cam = threading.Lock()          # ponytail: one global camera lock; gphoto2 allows one user at a time
paused = threading.Event()
LV_SECS = 120
lv = {"until": 0.0, "zoom": 1}
frame = {"jpg": None, "t": 0}
work = queue.Queue()            # downloaded RAWs waiting for processing
S = {                           # everything the page shows (served as /api/state)
    "battery": None, "lens": None, "seq": None, "focus": [], "advice": None, "hist": None,
    "latest": None, "stack": None, "stack_n": 0, "stack_rejected": 0, "labels": None, "solve": None,
    "meteors": [], "meteor_alert": 0, "darks": {}, "processing": 0, "af": None,
}
stack = astro.LiveStack()
gray_hist = []                  # recent bin-4 frames for meteor detection
hist_key = [None]               # (iso, exposure) of gray_hist: a change makes old frames incomparable
recent_hits = []                # streak boxes from the last 3 frames: a repeat in place is a light, not a meteor


def _overlap(a, b, pad=10):
    return (a["x"] - pad < b["x"] + b["w"] and b["x"] - pad < a["x"] + a["w"] and
            a["y"] - pad < b["y"] + b["h"] and b["y"] - pad < a["y"] + a["h"])


def new_streaks(hits):
    """Drop streaks that overlap one seen in the previous 3 frames (lit foreground, blinking lights)."""
    keep = [h for h in hits if not any(_overlap(h, o) for f in recent_hits for o in f)]
    recent_hits.append(hits); del recent_hits[:-3]
    return keep


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def free_camera():
    # macOS ptpcamerad grabs the camera and launchd respawns it instantly; stop it right before gphoto2 claims USB
    subprocess.run(["pkill", "-9", "-f", "/usr/libexec/ptpcamerad"], capture_output=True)


def gp(args, timeout=None, quiet=False):
    """Run gphoto2 with live view paused. Returns (rc, output)."""
    if not quiet:
        log("$ gphoto2 " + " ".join(args))
    paused.set()
    try:
        with cam:
            free_camera()
            r = subprocess.run(["gphoto2", *args], cwd=RAW, capture_output=True, text=True, timeout=timeout)
    finally:
        paused.clear()
    out = (r.stdout + r.stderr).strip()
    if not quiet:
        for line in [l for l in out.splitlines() if l.strip()][-6:]:
            log("  " + line)
    return r.returncode, out


def read_battery():
    rc, out = gp(["--get-config", "batterylevel"], timeout=20, quiet=True)
    for line in out.splitlines():
        if line.startswith("Current:"):
            v = line.split(":", 1)[1].strip()
            S["battery"] = v
            try:
                return int(v.rstrip("%"))
            except ValueError:
                return None
    return None


# ---------------- live view + focus ----------------
def liveview():
    """Run gphoto2 live view only while switched on and no command holds the camera."""
    while True:
        if paused.is_set() or time.time() > lv["until"]:
            time.sleep(0.2); continue
        z = lv["zoom"]
        with cam:
            free_camera()
            args = ["gphoto2", "--set-config", "viewfinder=1", "--set-config", f"eoszoom={z}"]
            if z > 1:
                args += ["--set-config", "eoszoomposition=2592,1728"]
            p = subprocess.Popen(args + ["--capture-movie", "--stdout"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            buf = b""
            while not paused.is_set() and time.time() < lv["until"] and lv["zoom"] == z:
                chunk = p.stdout.read(65536)
                if not chunk:
                    break
                buf += chunk
                s = buf.find(b"\xff\xd8"); e = buf.find(b"\xff\xd9", s + 2) if s >= 0 else -1
                while s >= 0 and e >= 0:
                    frame["jpg"], frame["t"] = buf[s:e + 2], time.time()
                    buf = buf[e + 2:]
                    s = buf.find(b"\xff\xd8"); e = buf.find(b"\xff\xd9", s + 2) if s >= 0 else -1
                if len(buf) > 8_000_000:
                    buf = b""
            p.terminate()
            try: p.wait(3)
            except subprocess.TimeoutExpired: p.kill()
        if time.time() > lv["until"]:
            log("live view off")
        time.sleep(0.5)


def focus_meter():
    """Half-flux radius of the brightest stars in live view, twice a second while it runs."""
    seen = 0
    while True:
        time.sleep(0.5)
        if not frame["jpg"] or frame["t"] == seen or time.time() - frame["t"] > 3:
            continue
        seen = frame["t"]
        try:
            r = astro.hfr(astro.load_gray_jpg(frame["jpg"]))
        except Exception:
            continue
        if r:
            S["focus"] = (S["focus"] + [{"t": round(seen, 1), "hfr": round(r["hfr"], 2), "stars": r["stars"],
                                         "peak": r["peak"], "zoom": lv["zoom"]}])[-240:]


# ---------------- star autofocus ----------------
AF_HOME = ["Far 3"] * 10       # run into the infinity end stop: a repeatable start point
AF = {"coarse": "Near 2", "coarse_n": 18, "fine": "Near 1", "fine_n": 15}   # step sizes/counts: tune per lens


def gp_focus_sweep(moves, tag):
    """One gphoto2 call (camera stays open, no mirror cycling): live view at 10x, then for each move
    (drive, capture?) drive the focus motor and optionally grab a live-view preview. Returns JPEG bytes list."""
    # ponytail: 1x full frame; works on Moon/bright planets anywhere in view. 10x needs a wait after viewfinder=1
    # and eoszoomposition's coordinate system is unmapped on the 550D: needed for focusing on ordinary stars.
    args = ["--set-config", "viewfinder=1", "--set-config", "eoszoom=1"]
    for drive, cap in moves:
        args += ["--set-config", f"manualfocusdrive={drive}", "--wait-event=400ms"]
        if cap:
            args += ["--capture-preview"]
    pat = os.path.join(RAW, f"thumb_af_{tag}_*.jpg")
    for p in glob.glob(pat): os.remove(p)
    # gphoto2 applies one --filename to every capture; %n numbers them, files arrive as thumb_<name>
    gp(["--filename", f"af_{tag}_%03n.jpg", "--force-overwrite"] + args, timeout=30 + 2 * len(moves), quiet=True)
    files = sorted(glob.glob(pat))
    out = [open(p, "rb").read() for p in files]
    for p in files: os.remove(p)
    n = sum(1 for _, c in moves if c)
    return out + [None] * (n - len(out))                   # missing frames score as "no star"


def gp_shot_sweep(moves, tag, iso="1600", exp="5"):   # 5 s: enough stars over city glow; ISO 1600 keeps sky unclipped
    """Like gp_focus_sweep but grabs real short exposures (small JPEG): sees ordinary stars live view can't.
    Drive in live view, leave it to shoot, re-enter for the next drive. Camera settings restored after."""
    keys = ["iso", "shutterspeed", "imageformat"]
    old = {}
    for k in keys:
        _, out = gp(["--get-config", k], timeout=20, quiet=True)
        old[k] = next((l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Current:")), None)
    args = ["--set-config", f"iso={iso}", "--set-config", f"shutterspeed={exp}", "--set-config", "imageformat=S"]
    for drive, cap in moves:
        args += ["--set-config", "viewfinder=1", "--set-config", f"manualfocusdrive={drive}", "--wait-event=400ms"]
        if cap:
            args += ["--set-config", "viewfinder=0", "--capture-image-and-download"]
    pat = os.path.join(RAW, f"af_{tag}_*.jpg")
    for p in glob.glob(pat): os.remove(p)
    try:
        gp(["--filename", f"af_{tag}_%03n.jpg", "--force-overwrite"] + args + ["--set-config", "viewfinder=0"],
           timeout=60 + 3 * len(moves) + 15 * sum(1 for _, c in moves if c), quiet=True)
    finally:
        restore = [a for k, v in old.items() if v for a in ("--set-config", f"{k}={v}")]
        if restore: gp(restore, timeout=30, quiet=True)
    files = sorted(glob.glob(pat))
    out = [open(p, "rb").read() for p in files]
    for p in files: os.remove(p)
    n = sum(1 for _, c in moves if c)
    return out + [None] * (n - len(out))


def score(jpg):
    """HFR of the brightest stars in a preview; inf when no star is found."""
    if not jpg:
        return float("inf")
    frame["jpg"], frame["t"] = jpg, time.time()          # show every step on the page
    r = astro.hfr(astro.load_gray_jpg(jpg))
    return r["hfr"] if r else float("inf")


def autofocus(sweep=gp_focus_sweep):
    """Coarse sweep inward from the infinity stop, then a fine sweep around the best coarse step,
    then drive to the best fine position. Always approaches from the same side (backlash)."""
    S["af"] = {"state": "running", "curve": [], "best": None, "note": ""}
    lv["until"] = 0
    log("autofocus: coarse sweep from infinity stop")
    c_moves = [(d, False) for d in AF_HOME] + [(AF["coarse"], True) for _ in range(AF["coarse_n"])]
    coarse = [score(j) for j in sweep(c_moves, "c")]
    S["af"]["curve"] = [{"pass": "coarse", "step": i + 1, "hfr": None if h == float("inf") else round(h, 2)} for i, h in enumerate(coarse)]
    if not coarse or min(coarse) == float("inf"):
        S["af"].update(state="failed", note="No star found. Aim at a bright star or planet, then retry.")
        log("autofocus: no star in view; aim at a bright star and retry"); return
    ib = int(np.argmin(coarse))                            # best coarse index (0 = 1 coarse step in)
    if ib == len(coarse) - 1:
        S["af"]["note"] = "Best was at the end of the coarse sweep; raise coarse_n if stars look soft."
    back = ib                                              # coarse index ib = ib+1 moves; start one coarse step short of it
    log(f"autofocus: coarse best at step {ib + 1} (HFR {coarse[ib]:.2f}); fine sweep")
    f_moves = [(d, False) for d in AF_HOME] + [(AF["coarse"], False)] * back + [(AF["fine"], True) for _ in range(AF["fine_n"])]
    fine = [score(j) for j in sweep(f_moves, "f")]
    S["af"]["curve"] += [{"pass": "fine", "step": i + 1, "hfr": None if h == float("inf") else round(h, 2)} for i, h in enumerate(fine)]
    if not fine or min(fine) >= coarse[ib]:                # fine pass no better: settle on coarse best
        final = [(d, False) for d in AF_HOME] + [(AF["coarse"], False)] * ib + [(AF["coarse"], True)]
        best = coarse[ib]
    else:
        jf = int(np.argmin(fine))
        final = [(d, False) for d in AF_HOME] + [(AF["coarse"], False)] * back + [(AF["fine"], False)] * jf + [(AF["fine"], True)]
        best = fine[jf]
    check = score(sweep(final, "x")[0])
    S["af"].update(state="done", best=round(best, 2), check=None if check == float("inf") else round(check, 2))
    log(f"autofocus: done. Best HFR {best:.2f}, now {check:.2f}. Leave the lens on AF and don't touch the ring.")
    if check > best * 1.3:
        S["af"]["note"] = "Final position is softer than the sweep's best (gear slack). Run again or nudge with Near 1/Far 1."
        log("  " + S["af"]["note"])


# ---------------- sequences / darks ----------------
STOP = threading.Event()
BATTERY_STOP = 15


CANON_SPEEDS = [30, 25, 20, 15, 13, 10, 8, 6, 5, 4, 3.2, 2.5, 2, 1.6, 1.3, 1, 0.8, 0.6, 0.5, 0.4, 0.3] + \
    [1 / d for d in (4, 5, 6, 8, 10, 13, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1250, 1600, 2000, 2500, 3200, 4000)]


def camera_speed(exp):
    """Nearest shutter speed the 550D offers (1/3 stops: there is no 12 s, it is 10 or 13)."""
    v = min(CANON_SPEEDS, key=lambda c: abs(np.log(c / exp)))
    return v, (f"{v:g}" if v >= 0.3 else f"1/{round(1 / v)}")


def shoot(iso, exp, name):
    """One exposure, downloaded straight to captures/raw. Bulb for > 30 s. Returns path or None."""
    args = ["--set-config", f"iso={iso}"]
    if exp > 30:
        args += ["--set-config", "shutterspeed=bulb", "--set-config", "eosremoterelease=Press Full",
                 f"--wait-event={int(round(exp))}s", "--set-config", "eosremoterelease=Release Full",
                 "--wait-event-and-download=15s"]
    else:
        v, txt = camera_speed(exp)
        if abs(v - exp) / exp > 0.02:
            log(f"  {exp:g} s is not a 550D speed; using {txt} s")
        args += ["--set-config", f"shutterspeed={txt}", "--capture-image-and-download"]
    args += ["--filename", name + ".%C", "--force-overwrite"]
    gp(args, timeout=exp + 60)
    hits = glob.glob(os.path.join(RAW, name + ".*"))
    return hits[0] if hits else None


def run_sequence(plan, kind, gap):
    """plan: list of {iso, exp, count}. kind: 'light' or 'dark'."""
    STOP.clear()
    total = sum(p["count"] for p in plan)
    est = sum(p["count"] * (p["exp"] + gap + 3) for p in plan)
    S["seq"] = {"kind": kind, "done": 0, "total": total, "started": time.time(), "eta_s": est, "state": "running", "note": ""}
    log(f"sequence start: {kind}, {total} shots, ~{est / 60:.0f} min")
    lv["until"] = 0                                      # live view off: saves battery, frees camera
    n = fails = 0
    try:
        for step in plan:
            iso, exp = step["iso"], step["exp"]
            for _ in range(step["count"]):
                if STOP.is_set():
                    S["seq"]["state"] = "stopped"; log("sequence stopped"); return
                if n % 5 == 0:
                    b = read_battery()
                    if b is not None and b <= BATTERY_STOP:
                        S["seq"]["state"] = "battery"; S["seq"]["note"] = f"stopped: battery {b}%"
                        log(f"battery {b}% <= {BATTERY_STOP}%: sequence stopped to protect the last shot"); return
                name = f"{kind}_{time.strftime('%H%M%S')}_iso{iso}_{exp:g}s"
                path = shoot(iso, exp, name)
                n += 1
                S["seq"]["done"] = n
                S["seq"]["eta_s"] = (time.time() - S["seq"]["started"]) / n * (total - n)
                fails = 0 if path else fails + 1
                if fails >= 3:                           # camera asleep/unplugged: don't burn through the plan
                    S["seq"]["state"] = "error"; S["seq"]["note"] = "camera lost: 3 failed shots in a row (asleep or unplugged?)"
                    log("3 failed shots in a row: sequence stopped. Wake/reconnect the camera and restart."); return
                if not path:
                    log("  shot failed (see above); continuing")
                elif kind == "light":
                    work.put((path, kind, iso, exp))
                else:
                    d = os.path.join(DRK, f"iso{iso}_{exp:g}s"); os.makedirs(d, exist_ok=True)
                    shutil.move(path, os.path.join(d, os.path.basename(path)))
                if gap:
                    time.sleep(gap)
        S["seq"]["state"] = "done"; log("sequence done")
        if kind == "dark":
            build_master_darks()
    finally:
        if S["seq"]["state"] == "running":
            S["seq"]["state"] = "error"


def build_master_darks():
    for d in sorted(glob.glob(os.path.join(DRK, "iso*_*s"))):
        if not os.path.isdir(d):
            continue
        key = os.path.basename(d)
        fs = sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(".cr2"))
        out = os.path.join(DRK, key + ".npy")
        if not fs or (os.path.exists(out) and os.path.getmtime(out) > max(map(os.path.getmtime, fs))):
            continue
        log(f"building master dark {key} from {len(fs)} frames")
        arr = np.median(np.stack([astro.decode_raw(f, os.path.join(TMP, "d.tif")) for f in fs[:15]]), 0)
        np.save(out, arr.astype(np.float16))
    S["darks"] = {os.path.basename(f)[:-4]: True for f in glob.glob(os.path.join(DRK, "*.npy"))}


def master_dark(iso, exp):
    """Exact (ISO, exposure) master dark, else same ISO scaled by exposure ratio, else None."""
    exact = os.path.join(DRK, f"iso{iso}_{exp:g}s.npy")
    if os.path.exists(exact):
        return np.load(exact).astype(np.float32)
    same = glob.glob(os.path.join(DRK, f"iso{iso}_*s.npy"))
    if same:
        e_of = lambda p: float(os.path.basename(p).split("_", 1)[1][:-5])
        f = min(same, key=lambda p: abs(e_of(p) - exp))
        return np.load(f).astype(np.float32) * (exp / e_of(f))
    return None


# ---------------- processing ----------------
def processor():
    while True:
        path, kind, iso, exp = work.get()
        S["processing"] = work.qsize() + 1
        try:
            process(path, iso, exp)
        except Exception as e:
            log(f"  processing failed for {os.path.basename(path)}: {e}")
        S["processing"] = work.qsize()


def process(path, iso, exp):
    base = os.path.splitext(os.path.basename(path))[0]
    L = astro.lens_info(path)
    iso = L["iso"] or iso or 800; exp = L["exposure"] or exp or 1
    L["max_untrailed_s"] = astro.max_untrailed(L["focal"], L["fnum"])
    L["scale_deg_px"] = astro.plate_scale(L["focal"])
    S["lens"] = L
    lin = astro.decode_raw(path, os.path.join(TMP, "p.tif"))
    dk = master_dark(iso, exp)
    if dk is not None:
        lin = np.clip(lin - dk, 0, None)
    l2 = astro.remove_hot(astro.bin2d(lin, 2)); del lin
    l4 = astro.bin2d(l2, 2)
    rep = astro.exposure_report(l4, iso, exp)
    if exp > L["max_untrailed_s"] * 1.15:
        rep["advice"] += f" At {L['focal']:.0f} mm stars trail past ~{L['max_untrailed_s']:g} s."
    if dk is None:
        rep["advice"] += " (No dark frames yet: hot pixels not removed.)"
    S["advice"], S["hist"] = rep["advice"], rep["hist"]
    out = os.path.join(CAP, base + ".jpg")
    astro.save_jpg(astro.stretch(l2), out)
    S["latest"] = os.path.basename(out)
    g4 = l4.mean(-1)              # unscaled: scaling short frames up amplifies their noise and hides faint meteors
    if hist_key[0] != (iso, exp):
        gray_hist.clear(); recent_hits.clear(); hist_key[0] = (iso, exp)
    hits = new_streaks(astro.streaks(g4, gray_hist[-5:]))
    gray_hist.append(g4); del gray_hist[:-6]
    if hits:
        shutil.copy(out, os.path.join(MET, os.path.basename(out)))
        S["meteors"].append({"file": os.path.basename(out), "t": time.strftime("%H:%M:%S"), "streaks": hits})
        S["meteor_alert"] += 1
        log(f"*** METEOR/STREAK in {base}: {len(hits)} streak(s), {hits[0]['length_px']} px long")
    ok = stack.add(l2, exp, iso)
    S["stack_n"], S["stack_rejected"] = stack.n, stack.rejected
    if ok == "restart":
        log("  view changed (3 frames would not align): started a new stack")
    elif not ok:
        log(f"  {base}: could not align to stack (clouds/bump?) - skipped")
    simg = stack.image()
    astro.save_jpg(astro.stretch(simg), os.path.join(CAP, "_stack.jpg"))
    S["stack"] = "_stack.jpg"
    if stack.n == 1 or stack.n % 5 == 0:
        label(simg, os.path.join(CAP, "_stack.jpg"), L)
    log(f"processed {base}: {rep['advice']}")


def label(lin2, jpg, L):
    st = astro.find_stars(lin2.mean(-1) - astro.background(lin2).mean(-1), n=40)
    sol = solve.solve(st, lin2.shape[1], lin2.shape[0], L["scale_deg_px"] * 2)
    if not sol:
        S["solve"] = {"ok": False}; log("  star labels: no match yet (need ~6 bright stars)"); return
    solve.draw_labels(jpg, os.path.join(CAP, "_labels.jpg"), sol)
    S["labels"] = "_labels.jpg"
    S["solve"] = {"ok": True, "matches": sol["matches"], "ra_h": round(sol["ra"] / 15, 2), "dec": round(sol["dec"], 1),
                  "names": [l["name"] for l in sol["labels"] if l["matched"]]}
    log(f"  star labels: {sol['matches']} stars matched ({', '.join(S['solve']['names'][:6])}...)")


# ---------------- HTTP ----------------
def PAGE():
    return open(os.path.join(HERE, "page.html"), encoding="utf-8").read()


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def local(self):
        return self.client_address[0] in ("127.0.0.1", "::1")

    def authed(self):
        if self.local():
            return True
        q = self.path.partition("?")[2]
        cookies = [c.strip() for c in self.headers.get("Cookie", "").split(";")]
        return f"k={TOKEN}" in q.split("&") or f"k={TOKEN}" in cookies

    def send(self, code, body, ctype, extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def file(self, folder, name, ctype="image/jpeg"):
        p = os.path.join(folder, os.path.basename(name))           # basename: no path escape
        if not os.path.isfile(p):
            return self.send(404, b"", "text/plain")
        return self.send(200, open(p, "rb").read(), ctype)

    def do_GET(self):
        if not self.authed():
            return self.send(403, "Open the link with ?k=<token> printed by the bridge.", "text/plain")
        path = self.path.split("?")[0]
        if path == "/":
            extra = {} if self.local() else {"Set-Cookie": f"k={TOKEN}; Path=/; SameSite=Strict; HttpOnly"}
            return self.send(200, PAGE(), "text/html; charset=utf-8", extra)
        if path == "/api/state":
            st = dict(S, live=time.time() < lv["until"], live_left=max(0, round(lv["until"] - time.time())),
                      zoom=lv["zoom"], log=open(LOG).read()[-6000:] if os.path.exists(LOG) else "",
                      phone=phone_url() if LAN and self.local() else None)
            return self.send(200, json.dumps(st), "application/json")
        if path == "/frame.jpg":
            if not frame["jpg"] or time.time() - frame["t"] > 5:
                return self.send(503, b"", "text/plain")
            return self.send(200, frame["jpg"], "image/jpeg")
        if path.startswith("/img/"):
            return self.file(CAP, path[5:])
        if path.startswith("/meteor/"):
            return self.file(MET, path[8:])
        return self.send(404, b"not found", "text/plain")

    def body(self):
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n).decode() if n else ""

    def do_POST(self):
        if not self.authed():
            return self.send(403, b"", "text/plain")
        path, _, q = self.path.partition("?")
        busy = bool(S["seq"]) and S["seq"]["state"] == "running"
        if path == "/live":
            if busy and q != "off":
                return self.send(409, "sequence running", "text/plain")
            on = q != "off"
            lv["until"] = time.time() + LV_SECS if on else 0
            log(f"live view {'on for %ds' % LV_SECS if on else 'off'}")
            return self.send(200, "ok", "text/plain")
        if path == "/zoom":
            lv["zoom"] = {"1": 1, "5": 5, "10": 10}.get(q, 1)
            S["focus"] = []
            log(f"live view zoom {lv['zoom']}x")
            return self.send(200, "ok", "text/plain")
        if path in ("/seq", "/darks"):
            if busy:
                return self.send(409, "sequence already running", "text/plain")
            try:
                d = json.loads(self.body())
                plan = [{"iso": int(p["iso"]), "exp": float(p["exp"]), "count": int(p["count"])} for p in d["plan"]]
                assert plan and all(100 <= p["iso"] <= 6400 and 0 < p["exp"] <= 600 and 0 < p["count"] <= 999 for p in plan)
                gap = max(0.0, min(60.0, float(d.get("gap", 0))))
            except Exception as e:
                return self.send(400, f"bad plan: {e}", "text/plain")
            kind = "dark" if path == "/darks" else "light"
            threading.Thread(target=run_sequence, args=(plan, kind, gap), daemon=True).start()
            return self.send(200, "started", "text/plain")
        if path == "/seq/stop":
            STOP.set(); return self.send(200, "stopping after current shot", "text/plain")
        if path == "/autofocus":
            if busy or (S.get("af") or {}).get("state") == "running":
                return self.send(409, "busy", "text/plain")
            def run():
                try:
                    autofocus(gp_shot_sweep if "shots" in q.split("&") else gp_focus_sweep)   # ?shots: real exposures, ordinary stars
                except Exception as e:
                    S["af"] = {"state": "failed", "note": str(e), "curve": []}; log(f"autofocus failed: {e}")
            threading.Thread(target=run, daemon=True).start()
            return self.send(200, "started", "text/plain")
        if path == "/nudge":                                 # manual focus step: Near1..3 / Far1..3
            d = {"n1": "Near 1", "n2": "Near 2", "f1": "Far 1", "f2": "Far 2"}.get(q)
            if not d or busy:
                return self.send(400, "bad/busy", "text/plain")
            score((gp_focus_sweep([(d, True)], "n") or [None])[0])
            lv["until"] = time.time() + LV_SECS
            return self.send(200, "ok", "text/plain")
        if path == "/stack/reset":
            stack.reset(); gray_hist.clear(); recent_hits.clear()
            S.update(stack=None, stack_n=0, stack_rejected=0, labels=None, solve=None)
            log("stack reset"); return self.send(200, "ok", "text/plain")
        if path == "/meteor/ack":
            S["meteor_alert"] = 0; return self.send(200, "ok", "text/plain")
        if path == "/battery":
            return self.send(200, str(read_battery()), "text/plain")
        if path == "/cmd":                                   # raw gphoto2 access: this Mac only
            if not self.local():
                return self.send(403, b"local only", "text/plain")
            t0 = time.time()
            rc, out = gp([a for a in self.body().splitlines() if a.strip()])
            for f in glob.glob(os.path.join(RAW, "*")):          # new RAWs from raw commands get processed too
                if f.lower().endswith(".cr2") and os.path.getmtime(f) >= t0 - 1:
                    work.put((f, "light", 0, 0))
            return self.send(200, out, "text/plain; charset=utf-8")
        return self.send(404, b"", "text/plain")


def phone_url():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); ip = s.getsockname()[0]; s.close()
    except OSError:
        ip = "<this-mac-ip>"
    return f"http://{ip}:{PORT}/?k={TOKEN}"


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    for t in (liveview, focus_meter, processor):
        threading.Thread(target=t, daemon=True).start()
    build_master_darks()
    log(f"bridge up on http://127.0.0.1:{PORT}")
    if LAN:
        log(f"phone link (home Wi-Fi only, keep private): {phone_url()}")
    Srv(("0.0.0.0" if LAN else "127.0.0.1", PORT), H).serve_forever()
