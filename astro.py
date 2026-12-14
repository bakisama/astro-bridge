"""Image processing for the astro bridge: RAW decode, darks, stretch, histogram/advice,
focus metric, meteor detection, live stacking. numpy + ImageMagick + rawconv only."""
import os, subprocess, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAWCONV = os.path.join(HERE, "rawconv")
W, H = 5184, 3456


# ---------- I/O ----------
def ensure_rawconv():
    if not os.path.exists(RAWCONV):
        subprocess.run(["swiftc", "-O", os.path.join(HERE, "rawconv.swift"), "-o", RAWCONV], check=True)


def decode_raw(path, tmp):
    """CR2 -> linear float32 HxWx3 in [0,1] (CoreImage, no tone curve: highlights keep colour)."""
    ensure_rawconv()
    subprocess.run([RAWCONV, path, tmp], check=True, capture_output=True)
    b = subprocess.run(["magick", tmp, "-alpha", "off", "-depth", "16", "rgb:-"],
                       check=True, capture_output=True).stdout
    os.remove(tmp)
    a = np.frombuffer(b, np.uint16).reshape(H, W, 3)
    return a.astype(np.float32) / 65535.0


def bin2d(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    a = a[:h, :w]
    return a.reshape(h // k, k, w // k, k, *a.shape[2:]).mean((1, 3))


def save_jpg(rgb01, path, quality=90):
    u8 = (np.clip(np.nan_to_num(rgb01), 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w = u8.shape[:2]
    subprocess.run(["magick", "-size", f"{w}x{h}", "-depth", "8", "rgb:-", "-quality", str(quality), path],
                   input=u8.tobytes(), check=True)


def load_gray_jpg(data):
    """JPEG bytes -> 2-D float32 grayscale."""
    out = subprocess.run(["magick", "-", "-colorspace", "gray", "-depth", "8", "-format", "%w %h\\n",
                          "-write", "info:-", "gray:-"], input=data, capture_output=True, check=True).stdout
    head, _, raw = out.partition(b"\n")
    w, h = map(int, head.split())
    return np.frombuffer(raw, np.uint8)[: w * h].reshape(h, w).astype(np.float32)


def lens_info(path):
    """Lens + focal length + aperture from the RAW's EXIF (no manual entry)."""
    exe = os.path.join(HERE, "exifinfo")
    if not os.path.exists(exe):
        subprocess.run(["swiftc", "-O", exe + ".swift", "-o", exe], check=True)
    f = subprocess.run([exe, path], capture_output=True, text=True).stdout.strip().split("|")
    def num(v):
        try:
            n, d = (v.split("/") + ["1"])[:2]; return float(n) / float(d)
        except Exception:
            return None
    fl = num(f[0]) if f else None
    return {"focal": fl or 18.0, "fnum": num(f[1]) if len(f) > 1 else None,
            "lens": (f[2].strip() if len(f) > 2 else "") or "unknown",
            "exposure": num(f[3]) if len(f) > 3 else None,
            "iso": int(num(f[4]) or 0) if len(f) > 4 and num(f[4]) else None}


def plate_scale(focal):
    """deg/px at full res from the 550D's 4.3 um pixel pitch (solver refines +-6%)."""
    return float(np.degrees(0.0043 / focal))


def max_untrailed(focal, fnum=None):
    """NPF-style rule for the 550D (4.3 um pixels): longest exposure before stars visibly trail."""
    n = fnum or (3.5 if focal < 40 else 5.6)
    return round((35 * n + 30 * 4.3) / focal * 0.8, 1)   # 0.8 = Delhi latitude safety margin


# ---------- stretch / display ----------
def background(a, k=32):
    """Smooth sky background (handles Delhi gradient): block medians, upsampled bilinearly."""
    h, w = a.shape[:2]
    bh, bw = h // k, w // k
    blocks = a[: bh * k, : bw * k].reshape(bh, k, bw, k, -1)
    med = np.median(blocks, axis=(1, 3))                     # bh x bw x C
    ys = (np.arange(h) + 0.5) / k - 0.5
    xs = (np.arange(w) + 0.5) / k - 0.5
    # edges + leftover rows/cols past the last full block: extrapolate linearly (horizon glow keeps rising)
    y0 = np.clip(np.floor(ys).astype(int), 0, max(bh - 2, 0)); y1 = np.minimum(y0 + 1, bh - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, max(bw - 2, 0)); x1 = np.minimum(x0 + 1, bw - 1)
    fy = (ys - y0)[:, None, None]; fx = (xs - x0)[None, :, None]
    top = med[y0][:, x0] * (1 - fx) + med[y0][:, x1] * fx
    bot = med[y1][:, x0] * (1 - fx) + med[y1][:, x1] * fx
    return (top * (1 - fy) + bot * fy).reshape(a.shape)


def _box(a, r=1):
    """Cheap (2r+1)^2 box blur over axes 0,1."""
    out = np.zeros_like(a); n = 0
    p = np.pad(a, ((r, r), (r, r)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out += p[dy:dy + a.shape[0], dx:dx + a.shape[1]]; n += 1
    return out / n


def remove_hot(a, k=5.0):
    """Cosmetic hot-pixel removal: replace isolated single-pixel spikes with their 3x3 median.
    Stars span several pixels so their neighbours are bright too and they are left alone."""
    out = a.copy()
    h, w = a.shape[:2]
    for c in range(a.shape[2]):
        ch = a[..., c]
        p = np.pad(ch, 1, mode="edge")
        nb = np.stack([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3) if (dy, dx) != (1, 1)])
        med = np.median(nb, axis=0)
        nmax = nb.max(0)
        d = ch - med
        sig = np.median(np.abs(d)) * 1.4826 + 1e-7
        hot = (d > k * sig) & (nmax - med < 0.35 * d)          # spike with no bright neighbours
        out[..., c] = np.where(hot, med, ch)
    return out


def stretch(lin, sky_target=0.05):
    """Gradient removal + star-calibrated colour + asinh stretch -> display RGB in [0,1].
    Sky lands at `sky_target` (neutral navy); only stars carry colour, so sky chroma noise is hidden."""
    a = lin - background(lin)
    lum = a.mean(-1)
    st = find_stars(lum, n=80)
    if len(st) >= 5:                                                      # white-balance on real stars
        xs_, ys_ = st[:, 0].astype(int), st[:, 1].astype(int)
        samp = np.stack([a[np.clip(ys_ + dy, 0, a.shape[0] - 1), np.clip(xs_ + dx, 0, a.shape[1] - 1)]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).sum(0)
        samp = samp[(samp > 0).all(1)]
        if len(samp) >= 5:
            gain = np.median(samp / samp.mean(1, keepdims=True), axis=0)
            a = a / np.clip(gain, 0.2, 5).astype(np.float32)
            lum = a.mean(-1)
    noise = np.median(np.abs(lum - np.median(lum))) * 1.4826 + 1e-7
    smooth = _box(_box(np.minimum(lum, 2.5 * noise)[..., None], 2), 2)[..., 0]   # blur sky only: stars clipped out first
    star = np.clip((_box(lum[..., None], 1)[..., 0] - 2.5 * noise) / (3 * noise), 0, 1)
    lum = lum * star + smooth * (1 - star)                                # stars untouched, sky smoothed
    noise = np.median(np.abs(lum - np.median(lum))) * 1.4826 + 1e-7
    top = np.percentile(lum, 99.98) + 1.5 * noise
    x = np.clip((lum + 1.5 * noise) / top, 0, None)
    xs = 1.5 * noise / top                                                # where the sky sits
    lo, hi = 1.0, 1e5                                                     # k so that sky -> sky_target
    for _ in range(40):
        k = (lo * hi) ** 0.5
        lo, hi = (k, hi) if np.arcsinh(k * xs) / np.arcsinh(k) < sky_target else (lo, k)
    y = np.clip(np.arcsinh(k * x) / np.arcsinh(k), 0, 1)
    col = _box(np.clip(a, 1e-7, None), 2)                                 # r=2 hides lens colour fringing
    col = col / np.clip(col.mean(-1, keepdims=True), 1e-7, None)
    col = np.clip(1 + (col - 1) * 1.3, 0, 3)
    col[lin.max(-1) > 0.95] = 1.0                                          # clipped cores: white, not magenta
    w = np.clip((y - 3 * sky_target) / (4 * sky_target), 0, 1)[..., None]   # colour only on stars
    navy = np.array([0.7, 0.85, 1.3], np.float32)
    return np.clip(y[..., None] * (navy * (1 - w) + col * w), 0, 1)


# ---------- histogram / exposure advice ----------
def exposure_report(lin, iso, shutter):
    """lin: full-res or binned linear RGB. Returns dict with histogram + human advice."""
    g = lin[..., 1]
    sky = float(np.median(g))
    clip = float((lin.max(-1) > 0.98).mean() * 100)
    hist = [np.histogram(np.sqrt(np.clip(lin[..., c], 0, 1)), bins=64, range=(0, 1))[0].tolist() for c in range(3)]
    if sky > 0.35:
        advice = f"Sky very bright ({sky:.0%} of range): halve exposure (ISO {max(100, iso // 2)} or {shutter / 2:.3g} s)."
    elif sky > 0.20:
        advice = f"Sky bright ({sky:.0%}): drop one step, e.g. ISO {max(100, iso // 2)}. Faint stars wash out above ~20%."
    elif sky < 0.04:
        advice = f"Sky dark ({sky:.0%}): room to go longer, e.g. {shutter * 2:.3g} s or ISO {min(6400, iso * 2)}."
    else:
        advice = f"Exposure good: sky at {sky:.0%} of range."
    if clip > 0.5:
        advice += f" {clip:.1f}% of pixels clipped."
    return {"sky": sky, "clip_pct": clip, "hist": hist, "advice": advice}


# ---------- stars ----------
def find_stars(gray, n=60, box=9):
    """Brightest local maxima with centroids. gray: 2-D float. Returns (x, y, flux) array."""
    g = gray - np.median(gray)
    sig = np.median(np.abs(g)) * 1.4826 + 1e-6
    h, w = g.shape
    r = box // 2
    pad = np.pad(g, r, mode="constant", constant_values=-1e9)
    mx = np.full_like(g, -1e9)
    for dy in range(box):
        for dx in range(box):
            np.maximum(mx, pad[dy:dy + h, dx:dx + w], out=mx)
    cand = np.argwhere((g == mx) & (g > 6 * sig))
    if len(cand) == 0:
        return np.zeros((0, 3), np.float32)
    vals = g[cand[:, 0], cand[:, 1]]
    order = np.argsort(-vals)
    out = []
    for i in order:
        y, x = cand[i]
        if y < r or x < r or y >= h - r or x >= w - r:
            continue
        p = np.clip(g[y - r:y + r + 1, x - r:x + r + 1], 0, None)
        edge = np.r_[p[0], p[-1], p[1:-1, 0], p[1:-1, -1]]
        if edge.mean() > 0.25 * g[y, x]:          # not point-like (lit wall, building edge, lamp glow): skip
            continue
        s = p.sum() + 1e-9
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        out.append((x + (p * xx).sum() / s, y + (p * yy).sum() / s, s))
        if len(out) >= n:
            break
    return np.array(out, np.float32).reshape(-1, 3)


def hfr(gray, n=8, r=12):
    """Median half-flux radius (px) of the brightest stars: smaller = sharper focus."""
    st = find_stars(gray, n=n, box=2 * r + 1)
    g = gray - np.median(gray)
    gs = _box(g[..., None], 1)[..., 0]                    # 3x3 mean: noise drops 3x, a real star barely does
    sig = max(np.median(np.abs(gs - np.median(gs))) * 1.4826, gs.std(), 0.5)   # floor: flat 8-bit frames have MAD 0
    vals = []
    for x, y, _ in st:
        xi, yi = int(round(x)), int(round(y))
        if gs[yi, xi] < 8 * sig:                          # noise blip, not a star
            continue
        p = np.clip(g[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1], 0, None)
        if p.size < (2 * r + 1) ** 2:
            continue
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        d = np.hypot(xx - (x - xi), yy - (y - yi)).ravel()
        f = p.ravel()
        o = np.argsort(d)
        c = np.cumsum(f[o])
        if c[-1] <= 0:
            continue
        vals.append(float(d[o][np.searchsorted(c, c[-1] / 2)]))
    if not vals:
        return None
    return {"hfr": float(np.median(vals)), "stars": len(vals), "peak": float(gray.max())}


# ---------- alignment / stacking ----------
def match_transform(ref, cur, tol=4.0, init=None):
    """Similarity transform cur->ref from two star lists (x,y,flux). Returns 2x3 matrix or None.
    init: known approximate transform; skips the translation vote and only refines."""
    if len(ref) < 6 or len(cur) < 6:
        return None
    R, C = ref[:25, :2], cur[:25, :2]
    if init is not None:                       # good guess: use every star, not just the brightest 25
        return _refine(ref[:, :2], cur[:, :2], np.asarray(init, float), tol)
    best = (0, None)
    # vote translations over bright-star pairs, then refine with nearest neighbours
    for i in range(min(10, len(C))):
        for j in range(min(15, len(R))):
            t = R[j] - C[i]
            d = np.linalg.norm((C + t)[:, None] - R[None], axis=2).min(1)
            k = int((d < tol * 2).sum())
            if k > best[0]:
                best = (k, t)
    if best[0] < 5:
        return None
    return _refine(R, C, np.array([[1, 0, best[1][0]], [0, 1, best[1][1]]], float), tol)


def _refine(R, C, M, tol):
    for _ in range(3):
        P = C @ M[:, :2].T + M[:, 2]
        d = np.linalg.norm(P[:, None] - R[None], axis=2)
        nn = d.argmin(1); ok = d[np.arange(len(C)), nn] < tol
        if ok.sum() < 4:
            return None
        src, dst = C[ok], R[nn[ok]]
        # least-squares similarity: [a -b tx; b a ty]
        A = np.zeros((2 * len(src), 4)); bvec = dst.ravel()
        A[0::2] = np.c_[src[:, 0], -src[:, 1], np.ones(len(src)), np.zeros(len(src))]
        A[1::2] = np.c_[src[:, 1], src[:, 0], np.zeros(len(src)), np.ones(len(src))]
        a, b, tx, ty = np.linalg.lstsq(A, bvec, rcond=None)[0]
        M = np.array([[a, -b, tx], [b, a, ty]])
    return M


def _quad(x, y, h, w):
    u, v = x / w - 0.5, y / h - 0.5
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)


def poly_fit(ref_xy, cur_xy, h, w):
    """2nd-order map ref->cur from matched star pairs. Wide-angle frames over tens of minutes:
    sky motion is not a pure rotation+shift (projection), corners need a gentle curve."""
    return np.linalg.lstsq(_quad(ref_xy[:, 0], ref_xy[:, 1], h, w), cur_xy, rcond=None)[0]   # 6x2


def warp(img, M, poly=None):
    """Apply cur->ref similarity M (or ref->cur quadratic poly) to img (bilinear). Output in ref frame."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if poly is not None:
        sx, sy = np.moveaxis(_quad(xx, yy, h, w) @ poly.astype(np.float32), -1, 0)
    else:
        Ai = np.linalg.inv(np.vstack([M, [0, 0, 1]]))
        sx = Ai[0, 0] * xx + Ai[0, 1] * yy + Ai[0, 2]
        sy = Ai[1, 0] * xx + Ai[1, 1] * yy + Ai[1, 2]
    x0 = np.floor(sx).astype(int); y0 = np.floor(sy).astype(int)
    fx = (sx - x0)[..., None]; fy = (sy - y0)[..., None]
    valid = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0c = np.clip(x0, 0, w - 2); y0c = np.clip(y0, 0, h - 2)
    out = (img[y0c, x0c] * (1 - fx) * (1 - fy) + img[y0c, x0c + 1] * fx * (1 - fy)
           + img[y0c + 1, x0c] * (1 - fx) * fy + img[y0c + 1, x0c + 1] * fx * fy)
    return out, valid


class LiveStack:
    """Running aligned, exposure-normalised weighted average at bin-2 (2592x1728).
    Mixed exposures/ISOs are fine: each frame is scaled to the first frame's exposure x ISO,
    weighted by exposure time, and its clipped pixels get zero weight, so short frames
    fill in bright-star cores that long frames burn out (simple HDR)."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = None; self.wsum = None; self.ref = None; self.n = 0; self.rejected = 0; self.k0 = None; self.miss = 0

    def add(self, lin2, exposure=1.0, iso=100):
        k = float(exposure) * float(iso)
        if self.k0 is None:
            self.k0 = k
        scale = self.k0 / k                       # bring this frame to the reference brightness
        wt = float(exposure)                       # longer exposure = more photons = more weight
        ok_px = (lin2.max(-1) < 0.95).astype(np.float32)
        img = lin2 * scale
        g = img.mean(-1)
        st = find_stars(g - background(img).mean(-1), n=80)   # remove sky glow/gradients first; 80: corners need stars too
        if self.sum is None:
            self.ref = self.ref0 = st; self.Mref = np.array([[1, 0, 0], [0, 1, 0]], float)
            self.sum = img * (wt * ok_px)[..., None]; self.wsum = wt * ok_px + 1e-6; self.n = 1
            return True
        # match to the last aligned frame (small step), then chain: the sky also rotates about the pole,
        # so after ~10 min a direct match to frame 1 is no longer close to a pure shift and fails
        Ms = match_transform(self.ref, st)
        M = None if Ms is None else match_transform(self.ref0, st, init=self.Mref @ np.vstack([Ms, [0, 0, 1]]))
        if M is None:
            self.rejected += 1; self.miss += 1
            if self.miss >= 3:                     # camera was re-aimed: start a fresh stack here
                self.reset(); return self.add(lin2, exposure, iso) and "restart"
            return False
        self.miss = 0; self.ref = st; self.Mref = M
        h, wd = g.shape
        P = st[:, :2] @ M[:, :2].T + M[:, 2]                  # this frame's stars in ref coords
        d = np.linalg.norm(P[:, None] - self.ref0[None, :, :2], axis=2); nn = d.argmin(1); ok = d[np.arange(len(P)), nn] < 3
        poly = poly_fit(self.ref0[nn[ok], :2], st[ok, :2], h, wd) if ok.sum() >= 15 else None   # ponytail: else plain similarity
        w, valid = warp(np.concatenate([img, ok_px[..., None]], -1), M, poly)
        m = valid * w[..., 3] * wt
        self.sum += w[..., :3] * m[..., None]; self.wsum += m; self.n += 1
        return True

    def image(self):
        # sky drifts during the burst: edges get few frames (noisy, red tint) -> crop to well-covered area
        good = self.wsum >= 0.9 * self.wsum.max()
        y0, y1, x0, x1 = 0, good.shape[0], 0, good.shape[1]
        while y1 - y0 > 64 and x1 - x0 > 64:          # peel the worst edge until every edge is fully covered
            g = good[y0:y1, x0:x1]
            e = {"t": g[0].mean(), "b": g[-1].mean(), "l": g[:, 0].mean(), "r": g[:, -1].mean()}
            k = min(e, key=e.get)
            if e[k] >= 0.99: break
            if k == "t": y0 += 1
            elif k == "b": y1 -= 1
            elif k == "l": x0 += 1
            else: x1 -= 1
        return (self.sum / self.wsum[..., None])[y0:y1, x0:x1]


# ---------- meteors ----------
def streaks(gray_now, gray_hist, min_len=25):
    """Bright elongated features in gray_now absent from the median of recent frames.
    gray_*: bin-4 grayscale (1296x864). Returns list of dicts (x0,y0,x1,y1,length)."""
    if len(gray_hist) < 2:
        return []
    flat = lambda g: g - background(g[..., None], 16)[..., 0]   # frames differ in sky level/gradient
    ref = np.median(np.stack([flat(g) for g in gray_hist]), axis=0)
    d = flat(gray_now) - ref
    sig = np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6
    mask = d > 4 * sig
    if mask.sum() < min_len:
        return []
    pgm = os.path.join(HERE, ".mask.pgm")
    h, w = mask.shape
    with open(pgm, "wb") as f:
        f.write(b"P5 %d %d 255\n" % (w, h)); f.write((mask * 255).astype(np.uint8).tobytes())
    out = subprocess.run(["magick", pgm, "-morphology", "Close", "Disk:1.5", "-define",
                          "connected-components:verbose=true", "-define", "connected-components:area-threshold=8",
                          "-connected-components", "8", "null:"], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines()[1:]:
        p = line.split()
        if len(p) < 5 or not p[-1].startswith(("gray(255", "srgb(255", "gray(100%")):
            continue
        bw, bh = map(int, p[1].split("+")[0].split("x"))
        area = int(p[3])
        L = (bw ** 2 + bh ** 2) ** 0.5
        if L >= min_len and area < 0.5 * bw * bh + 3 * L:     # long and thin
            x, y = map(int, p[1].split("+")[1:3])
            found.append({"x": x, "y": y, "w": bw, "h": bh, "length_px": round(L * 4)})
    return found


if __name__ == "__main__":
    _n = np.random.default_rng(1).normal(5, 3, (300, 400)).astype(np.float32)
    assert hfr(_n) is None, "hfr must ignore pure noise"
    _r = np.tile(np.linspace(1, 2, 170, dtype=np.float32)[:, None, None], (1, 90, 3))   # horizon ramp, odd size
    assert np.abs(background(_r) - _r).max() < 0.02, "background must follow gradient to the edges"
    _w = np.zeros((200, 200), np.float32); _w[100:, 120:] = 100; _w[50, 50] = 80   # lit wall + one star
    assert len(find_stars(_w)) == 1 and abs(find_stars(_w)[0, 0] - 50) < 1, "walls are not stars"
    assert hfr(np.random.default_rng(2).integers(0, 4, (300, 400)).astype(np.float32)) is None, "flat dark frame"     # self-check on synthetic data
    rng = np.random.default_rng(1)
    base = rng.normal(0.1, 0.002, (864, 1296)).astype(np.float32)
    for x, y in rng.integers(30, 800, (40, 2)):
        base[y - 2:y + 3, x - 2:x + 3] += 0.3
    hist = [base + rng.normal(0, 0.002, base.shape) for _ in range(4)]
    now = base + rng.normal(0, 0.002, base.shape)
    for t in range(80):
        now[300 + t // 2, 400 + t] += 0.2
    s = streaks(now * 255, [h * 255 for h in hist])
    assert len(s) == 1 and s[0]["length_px"] > 250, s
    assert not streaks(hist[0] * 255, [h * 255 for h in hist[1:]])
    st = find_stars(base); M = np.array([[1, 0, 7.0], [0, 1, -4.0]])
    moved = np.zeros_like(base); moved[:-10, 10:] = base[10:, :-10]  # shift by (+10,-10)
    M = match_transform(find_stars(base), find_stars(moved))
    assert M is not None and abs(M[0, 2] + 10) < 1 and abs(M[1, 2] - 10) < 1, M
    # stack must keep aligning while the field slowly rotates (fixed tripod): 20 frames, 0.4 deg each about a far pole
    _pts = np.random.default_rng(3).uniform([20, 20], [880, 580], (60, 2)); _fl = np.random.default_rng(4).uniform(0.1, 0.6, 60); _ls = LiveStack(); _yy, _xx = np.mgrid[0:600, 0:900]
    for _i in range(20):
        _a = np.radians(0.4 * _i); _c = np.array([450, -1500.0])
        _p = (_pts - _c) @ np.array([[np.cos(_a), np.sin(_a)], [-np.sin(_a), np.cos(_a)]]) + _c
        _im = np.full((600, 900), 0.1, np.float32)
        for (_x, _y), _f in zip(_p, _fl):
            if 3 < _x < 896 and 3 < _y < 596:
                _im[int(_y) - 1:int(_y) + 2, int(_x) - 1:int(_x) + 2] += _f
        _ls.add(np.repeat(_im[..., None], 3, -1))
    assert _ls.n == 20 and _ls.rejected == 0, (_ls.n, _ls.rejected)
    _q = np.random.default_rng(5).uniform(0, [900, 600], (40, 2)); _c = np.c_[_q[:, 0] + 3 + 0.00002 * _q[:, 0] ** 2, _q[:, 1] - 2 + 0.00003 * _q[:, 0] * _q[:, 1]]
    _pc = poly_fit(_q, _c, 600, 900); assert np.abs(_quad(_q[:, 0], _q[:, 1], 600, 900) @ _pc - _c).max() < 1e-6, "quadratic map"
    print("astro self-check ok")
