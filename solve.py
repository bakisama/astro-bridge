"""Blind star identification for wide-field frames with known plate scale (from lens EXIF).
Matches the brightest detected stars against a bright-star catalogue by pair angles,
then labels catalogue stars in the frame. numpy only."""
import numpy as np

# name, RA deg, Dec deg, mag (J2000). Winter/Delhi sky first; Gemini/Orion/CMa entries were
# verified to 1-4 px against tonight's frames by the best-of agents.
CAT = """Sirius 101.287 -16.716 -1.46
Canopus 95.988 -52.696 -0.74
Arcturus 213.915 19.182 -0.05
Vega 279.235 38.784 0.03
Capella 79.172 45.998 0.08
Rigel 78.634 -8.202 0.13
Procyon 114.825 5.225 0.34
Betelgeuse 88.793 7.407 0.45
Achernar 24.429 -57.237 0.46
Altair 297.696 8.868 0.76
Aldebaran 68.980 16.509 0.86
Spica 201.298 -11.161 0.97
Antares 247.352 -26.432 1.06
Pollux 116.329 28.026 1.14
Fomalhaut 344.413 -29.622 1.16
Deneb 310.358 45.280 1.25
Regulus 152.093 11.967 1.36
Adhara 104.656 -28.972 1.50
Castor 113.650 31.888 1.58
Bellatrix 81.283 6.350 1.64
Elnath 81.573 28.607 1.65
Alnilam 84.053 -1.202 1.69
Alnitak 85.190 -1.943 1.77
Alioth 193.507 55.960 1.77
Dubhe 165.932 61.751 1.79
Mirfak 51.081 49.861 1.79
Wezen 107.098 -26.393 1.83
Alkaid 206.885 49.313 1.86
Menkalinan 89.882 44.947 1.90
Alhena 99.428 16.399 1.93
Polaris 37.955 89.264 1.98
Mirzam 95.675 -17.956 1.98
Alphard 141.897 -8.659 1.99
Hamal 31.793 23.462 2.00
Algieba 154.993 19.842 2.01
Diphda 10.897 -17.987 2.04
Saiph 86.939 -9.670 2.07
Alpheratz 2.097 29.091 2.07
Mirach 17.433 35.621 2.07
Rasalhague 263.734 12.560 2.08
Kochab 222.676 74.156 2.08
Almach 30.975 42.330 2.10
Algol 47.042 40.956 2.12
Denebola 177.265 14.572 2.13
Mizar 200.981 54.925 2.23
Mintaka 83.002 -0.299 2.23
Alphecca 233.672 26.715 2.23
Sadr 305.557 40.257 2.23
Schedar 10.127 56.537 2.24
Eltanin 269.152 51.489 2.24
Caph 2.295 59.150 2.28
Izar 221.247 27.074 2.37
Merak 165.460 56.382 2.37
Enif 326.046 9.875 2.39
Scheat 345.944 28.083 2.42
Phecda 178.458 53.695 2.44
Navi 14.177 60.717 2.47
Markab 346.190 15.205 2.48
Menkar 45.570 4.090 2.54
Zosma 168.527 20.524 2.56
Arneb 83.183 -17.822 2.58
Gienah 183.952 -17.542 2.59
Unukalhai 236.067 6.426 2.63
Sheratan 28.660 20.808 2.64
Ruchbah 21.454 60.235 2.68
Muphrid 208.671 18.398 2.68
Hatysa 83.858 -5.910 2.77
Nihal 82.061 -20.759 2.81
Pleiades 56.871 24.105 2.87
Tejat 95.740 22.514 2.87
Gomeisa 111.788 8.289 2.89
Cor_Caroli 194.007 38.318 2.89
Mebsuta 100.983 25.131 2.98
Tianguan 84.411 21.142 3.00
Albireo 292.680 27.960 3.05
Zeta_Hya 133.848 5.946 3.11
Talitha 134.802 48.042 3.12
Alpha_Lyn 140.264 34.393 3.13
Theta_UMa 143.218 51.677 3.17
Propus 93.719 22.507 3.28
Megrez 183.857 57.033 3.31
Xi_Gem 101.322 12.896 3.35
Epsilon_Hya 131.694 6.419 3.38
Meissa 83.784 9.934 3.39
Tarf 124.129 9.186 3.52
Wasat 110.031 21.982 3.53
Ain 67.154 19.180 3.53
Kappa_Gem 116.112 24.398 3.57
Lambda_Gem 109.523 16.540 3.58
Theta_Gem 103.197 33.961 3.60
Beta_Mon 97.204 -7.033 3.76
Mekbuda 106.027 20.570 3.79
Iota_Gem 111.432 27.798 3.79
Alpha_Mon 115.312 -9.551 3.93
Delta_Cnc 131.171 18.154 3.94
Gamma_Mon 93.714 -6.275 3.98
Iota_Cnc 131.674 28.760 4.02"""

NAMES, RA, DEC, MAG = [], [], [], []
for line in CAT.splitlines():
    n, r, d, m = line.split()
    NAMES.append(n.replace("_", " ")); RA.append(float(r)); DEC.append(float(d)); MAG.append(float(m))
RA, DEC, MAG = map(np.array, (RA, DEC, MAG))
_r, _d = np.radians(RA), np.radians(DEC)
SKY = np.c_[np.cos(_d) * np.cos(_r), np.cos(_d) * np.sin(_r), np.sin(_d)]   # unit vectors


def _cam_vectors(xy, cx, cy, scale_deg):
    s = np.radians(scale_deg)
    v = np.c_[(xy[:, 0] - cx) * s, (xy[:, 1] - cy) * s, np.ones(len(xy))]   # x right, y down, z out: right-handed
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _triad(a, b):
    t1 = a; t2 = np.cross(a, b); t2 /= np.linalg.norm(t2); t3 = np.cross(t1, t2)
    return np.c_[t1, t2, t3]


def _project(R, cx, cy, scale_deg):
    c = SKY @ R            # sky -> camera (R maps camera -> sky)
    s = np.radians(scale_deg)
    front = c[:, 2] > 0.2
    with np.errstate(divide="ignore", invalid="ignore"):
        x = c[:, 0] / c[:, 2] / s + cx
        y = c[:, 1] / c[:, 2] / s + cy
    return np.c_[x, y], front


def solve(stars_xyf, width, height, scale_deg, **kw):
    """Try plate scales within +-6% of nominal (focal-length rounding, distortion); keep the best."""
    best = None
    for f in (1.0, 0.97, 1.03, 0.94, 1.06):
        r = _solve(stars_xyf, width, height, scale_deg * f, **kw)
        if r and (best is None or r["matches"] > best["matches"]):
            best = r; best["scale_deg"] = scale_deg * f
    return best


def _solve(stars_xyf, width, height, scale_deg, tol_px=None, nbright=12, nstars=35):
    """stars_xyf: (x,y,flux) sorted bright-first. Returns dict with matches + label positions, or None."""
    if len(stars_xyf) < 6:
        return None
    cx, cy = width / 2, height / 2
    tol = tol_px or max(6.0, 0.25 / scale_deg)            # ~0.25 deg: allows 18 mm edge distortion
    xy = stars_xyf[:nstars, :2]
    V = _cam_vectors(xy, cx, cy, scale_deg)
    fov = np.degrees(np.hypot(width, height) * np.radians(scale_deg)) * 0.6
    bright = MAG <= 3.6
    idx = np.where(bright)[0]
    S = SKY[idx]
    ang = np.degrees(np.arccos(np.clip(S @ S.T, -1, 1)))
    ci, cj = np.where((ang < fov) & (ang > 0.5))
    pa = ang[ci, cj]
    order = np.argsort(pa); ci, cj, pa = ci[order], cj[order], pa[order]
    best = (0, None)
    nb = min(nbright, len(V))
    for i in range(nb):
        for j in range(i + 1, nb):
            th = np.degrees(np.arccos(np.clip(V[i] @ V[j], -1, 1)))
            lo, hi = np.searchsorted(pa, [th * 0.99 - 0.15, th * 1.01 + 0.15])
            Tc = _triad(V[i], V[j])
            for k in range(lo, hi):
                R = _triad(S[ci[k]], S[cj[k]]) @ Tc.T
                P, front = _project(R, cx, cy, scale_deg)
                inside = front & bright & (P[:, 0] > -tol) & (P[:, 0] < width + tol) & (P[:, 1] > -tol) & (P[:, 1] < height + tol)
                if inside.sum() < 4:
                    continue
                d = np.linalg.norm(P[inside][:, None] - xy[None], axis=2)
                score = int((d.min(1) < tol).sum())
                if score > best[0]:
                    best = (score, R)
    if best[0] < 5:
        return None
    R = best[1]
    for _ in range(3):        # refine rotation on all matches (Kabsch)
        P, front = _project(R, cx, cy, scale_deg)
        d = np.linalg.norm(P[:, None] - xy[None], axis=2)
        cat_i = np.where(front & (d.min(1) < tol))[0]
        if len(cat_i) < 4:
            break
        img_i = d[cat_i].argmin(1)
        A, B = V[img_i], SKY[cat_i]
        U, _, Vt = np.linalg.svd(A.T @ B)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = (U @ D @ Vt).T
    P, front = _project(R, cx, cy, scale_deg)
    d = np.linalg.norm(P[:, None] - xy[None], axis=2)
    matched = front & (d.min(1) < tol)
    inframe = front & (P[:, 0] > 0) & (P[:, 0] < width) & (P[:, 1] > 0) & (P[:, 1] < height)
    centre = R @ np.array([0, 0, 1.0])
    ra_c = np.degrees(np.arctan2(centre[1], centre[0])) % 360
    dec_c = np.degrees(np.arcsin(centre[2]))
    labels = [{"name": NAMES[i], "x": float(P[i, 0]), "y": float(P[i, 1]), "mag": float(MAG[i]),
               "matched": bool(matched[i])} for i in np.where(inframe & (matched | (MAG < 2.2)))[0]]
    return {"matches": int(matched.sum()), "ra": ra_c, "dec": dec_c,
            "resid_px": float(np.median(d.min(1)[matched])) if matched.any() else None, "labels": labels}


def draw_labels(src_jpg, dst_jpg, sol, scale=1.0):
    """Burn thin circles + names into a copy of the image (ImageMagick)."""
    import subprocess
    font = "/System/Library/Fonts/Supplemental/Arial.ttf"
    draw = []
    for L in sol["labels"]:
        x, y = L["x"] * scale, L["y"] * scale
        r = 14 if L["matched"] else 10
        draw += ["-stroke", "#c8d2e6" if L["matched"] else "#7d879a", "-strokewidth", "1.5", "-fill", "none",
                 "-draw", f"circle {x:.0f},{y:.0f} {x + r:.0f},{y:.0f}",
                 "-stroke", "none", "-fill", "#dde4f2", "-draw", f"text {x + r + 4:.0f},{y + 5:.0f} '{L['name']}'"]
    cap = f"{sol['matches']} stars matched · centre RA {sol['ra'] / 15:.2f}h Dec {sol['dec']:+.1f}°"
    subprocess.run(["magick", src_jpg, "-font", font, "-pointsize", "18", *draw,
                    "-fill", "#9aa6bd", "-gravity", "southwest", "-annotate", "+12+10", cap, dst_jpg], check=True)
