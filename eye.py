#!/usr/bin/env python3
"""Eye - Crimson :: realistic 3D spherical ASCII eye.

Install:  pip install numpy opencv-python pillow
Run:      python eye.py            (window, eye follows your cursor)
          python eye.py --camera   (eye follows your face; nothing is saved or sent)
          python eye.py --record demo.mp4 --seconds 14   (offscreen video)

Keys (eye window focused):
  q / Esc  quit        space  blink        o  overdrive on/off
  g        glitch      f      fullscreen
Hover the cursor over the pupil -> OVERDRIVE.
"""
import argparse
import ctypes
import math
import os
import platform
import random
import sys
import threading
import time

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

COLS, ROWS = 176, 72          # glyph grid
CW, CH = 7, 12                # glyph cell (px)
SS = 2                        # supersampling of the shading grid
W_PX, H_PX = COLS * CW, ROWS * CH
SW, SH = COLS * SS, ROWS * SS
WIN = "Eye - Crimson"
CHARSET = " .'`:-~=+*sSo8$&%W#M@"
F32 = np.float32
cv2.setUseOptimized(True)
NEUTRAL_PITCH = 0.10          # eyeball sits a bit low in the lids; this lifts the straight-ahead gaze


def configure(cols=None, rows=None):
    """Change the glyph grid (e.g. to match a fullscreen aspect). Call before Eye()."""
    global COLS, ROWS, W_PX, H_PX, SW, SH
    if cols:
        COLS = int(cols)
    if rows:
        ROWS = int(rows)
    W_PX, H_PX = COLS * CW, ROWS * CH
    SW, SH = COLS * SS, ROWS * SS


# ----------------------------------------------------------------- helpers
def sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def noise(rs, h, w, ch, cw, wrap=False):
    small = rs.rand(max(ch, 2), max(cw, 2)).astype(F32)
    if wrap:
        big = np.tile(small, (1, 3))
        out = cv2.resize(big, (w * 3, h), interpolation=cv2.INTER_CUBIC)
        return out[:, w:2 * w]
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def fbm(rs, h, w, ch, cw, octaves, wrap=False, gain=0.5):
    acc, amp, tot = np.zeros((h, w), F32), 1.0, 0.0
    for o in range(octaves):
        acc += amp * noise(rs, h, w, ch * 2 ** o, cw * 2 ** o, wrap)
        tot += amp
        amp *= gain
    acc /= tot
    return (acc - acc.min()) / (np.ptp(acc) + 1e-6)


def col(*rgb):
    return np.array(rgb, F32)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


# ----------------------------------------------------------------- glyphs
def load_font(size):
    cands = [("/System/Library/Fonts/Menlo.ttc", 1), ("/System/Library/Fonts/Monaco.ttf", 0),
             ("C:/Windows/Fonts/consolab.ttf", 0), ("C:/Windows/Fonts/consola.ttf", 0),
             ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
             ("DejaVuSansMono-Bold.ttf", 0)]
    for path, idx in cands:
        try:
            return ImageFont.truetype(path, size, index=idx)
        except Exception:
            pass
    return ImageFont.load_default()


def build_glyphs():
    font = load_font(11)
    atlas = np.zeros((len(CHARSET), CH, CW), F32)
    for i, chx in enumerate(CHARSET):
        if chx == " ":
            continue
        im = Image.new("L", (CW, CH), 0)
        d = ImageDraw.Draw(im)
        bb = d.textbbox((0, 0), chx, font=font)
        d.text(((CW - (bb[2] - bb[0])) / 2 - bb[0], (CH - (bb[3] - bb[1])) / 2 - bb[1]),
               chx, fill=255, font=font)
        atlas[i] = np.asarray(im, F32) / 255.0
    cov = atlas.reshape(len(CHARSET), -1).mean(1)
    order = np.argsort(cov)
    atlas, cov = atlas[order], cov[order]
    cov = cov / cov.max()
    lut = np.array([np.argmin(np.abs(cov - v / 255.0)) for v in range(256)], np.int32)
    return atlas, lut


# ----------------------------------------------------------------- textures
def build_iris(rs):
    """Iris in polar space: rows = pupil edge -> limbus, cols = angle."""
    H, W = 256, 1024
    r = np.linspace(0, 1, H, dtype=F32)[:, None]
    f1 = fbm(rs, H, W, 3, 48, 3, True)
    f2 = fbm(rs, H, W, 4, 130, 2, True)
    f3 = fbm(rs, H, W, 2, 260, 1, True)
    fib = 0.55 * f1 + 0.3 * f2 + 0.15 * f3
    fib = cv2.GaussianBlur(fib, (1, 0), sigmaX=0.1, sigmaY=9)
    fib = (fib - fib.min()) / np.ptp(fib)
    relief = np.clip((fib - np.roll(fib, 3, axis=1)) * 6.0, -1, 1)
    crypt = fbm(rs, H, W, 6, 48, 2, True)
    crypts = sm(0.66, 0.8, crypt) * sm(0.15, 0.3, r) * (1 - sm(0.7, 0.85, r))
    jag = fbm(rs, 1, W, 1, 22, 3, True)
    collar_r = 0.30 + 0.10 * (jag - 0.5)
    collar = np.exp(-((r - collar_r) / 0.05) ** 2)
    furrow = 0.5 + 0.5 * np.cos((r * 5.5 + 0.6 * f1) * 2 * math.pi)
    v = np.clip(fib ** 1.5 + 0.25 * relief, 0, 1)

    deep, red, pink, white = col(.22, .01, .04), col(.82, .10, .15), col(.97, .55, .58), col(1., .9, .88)
    c = mix(np.broadcast_to(deep, (H, W, 3)), red, sm(0.08, 0.5, v))
    c = mix(c, pink, sm(0.45, 0.8, v))
    c = mix(c, white, sm(0.78, 1.0, v) * 0.8)
    c *= (1.0 + 0.45 * relief)[..., None]
    c = mix(c, col(1., .75, .72), collar * 0.55)
    c *= (1 - 0.65 * crypts)[..., None]
    c *= (0.85 + 0.15 * furrow)[..., None]
    c *= (1 - 0.92 * sm(0.80, 1.0, r))[..., None]            # limbal ring
    c *= (1 - 0.55 * (1 - sm(0.0, 0.10, r)))[..., None]      # dark pupillary ruff
    c = mix(c, col(.55, .05, .08), (1 - sm(0.0, 0.04, r)) * 0.8)
    return np.clip(c, 0, 1.2).astype(F32)


def build_sclera(rs):
    """Sclera in eyeball lon/lat space: ch0 = veins, ch1 = blotchy redness."""
    H, W = 512, 1024
    lat = np.linspace(-math.pi / 2, math.pi / 2, H, dtype=F32)[:, None]
    lon = np.linspace(-math.pi, math.pi, W, dtype=F32)[None, :]
    ang = np.arccos(np.clip(np.cos(lat) * np.cos(lon), -1, 1))

    def ridged(ch, cw, octv, pw):
        n = fbm(rs, H, W, ch, cw, octv, True, gain=0.55)
        return (1 - np.abs(2 * n - 1)) ** pw

    trunk = ridged(3, 6, 4, 22)
    branch = ridged(7, 14, 3, 30)
    capil = ridged(14, 28, 2, 40)
    reach = sm(0.30, 1.0, ang)
    veins = np.clip(trunk * 1.5 * sm(0.4, 1.1, ang) + branch * 0.9 * reach + capil * 0.6 * reach, 0, 1)
    veins = np.clip(cv2.GaussianBlur(veins, (0, 0), 2.2) * 2.6, 0, 1)
    blotch = fbm(rs, H, W, 4, 8, 3, True) * sm(0.45, 1.3, ang)
    # RAGE map: the same vessel tree, but engorged -> thicker trunks, branches pushing towards the iris,
    # plus a web of fine capillaries that is invisible on a calm eye
    capil2 = ridged(24, 48, 2, 34)
    reach2 = sm(0.16, 0.65, ang)
    sw = (trunk * 1.8 * sm(0.25, 1.0, ang) + branch * 1.4 * reach2 + capil * 1.1 * reach2
          + capil2 * 0.9 * reach2)
    sw = np.clip(cv2.GaussianBlur(sw, (0, 0), 2.6) * 2.1, 0, 1)
    sw = np.maximum(sw, veins)
    return np.dstack([veins, blotch, sw]).astype(F32)


def heartbeat(t, bpm):
    """Lub-dub pulse 0..1."""
    ph = (t * bpm / 60.0) % 1.0
    return min(1.0, math.exp(-((ph - 0.04) / 0.05) ** 2) + 0.6 * math.exp(-((ph - 0.24) / 0.06) ** 2))


# ----------------------------------------------------------------- renderer
class Eye:
    def __init__(self, seed=7):
        rs = np.random.RandomState(seed)
        self.atlas, self.lut = build_glyphs()
        self.iris_tex = build_iris(rs)
        self.sclera_tex = build_sclera(rs)
        unit = (H_PX / 2.0)
        xs = (np.arange(SW, dtype=F32) + 0.5 - SW / 2) * (CW / SS) / unit
        ys = (np.arange(SH, dtype=F32) + 0.5 - SH / 2) * (CH / SS) / unit
        self.X, self.Y = np.meshgrid(xs, ys)
        self.unit = unit
        self.skin_n = fbm(rs, SH, SW, 6, 14, 4)
        self.skin_fine = noise(rs, SH, SW, SH // 2, SW // 2)
        self.wrinkle_n = fbm(rs, SH, SW, 3, 6, 3)
        self.cell_grain = rs.rand(ROWS, COLS).astype(F32)
        self.lash_seed = [(rs.rand(), rs.rand(), rs.rand(), rs.rand()) for _ in range(260)]
        self.pitch = 0.0
        yy, xx = np.mgrid[0:H_PX, 0:W_PX].astype(F32)
        d = np.sqrt(((xx - W_PX / 2) / (W_PX / 2)) ** 2 + ((yy - H_PX / 2) / (H_PX / 2)) ** 2)
        self.vign = (1 - 0.55 * sm(0.55, 1.45, d))[..., None].astype(F32)
        self.scan = np.ones((H_PX, 1, 1), F32)
        self.scan[::3] = 0.8
        self.L_EYE = 1.36
        self.CY = 0.03

    # lid curves (scene units, y down)
    def lids(self, x, open_, widen):
        L, cy = self.L_EYE, self.CY
        s = np.clip(x / L, -1, 1)
        base = np.clip(1 - s * s, 0, 1)
        look = self.pitch                                  # lids follow the gaze (>0 = looking down)
        sq = getattr(self, "squint", 0.0)                 # squint: lower lid rises, upper drops a bit
        up = cy - 0.76 * widen * base ** 0.72 * (1 - 0.10 * s) + 0.40 * look * base + 0.10 * sq * base
        lo = cy + 0.48 * (0.9 + 0.1 * widen) * base ** 0.95 * (1 + 0.06 * s) + 0.14 * look * base - 0.26 * sq * base ** 0.8
        meet = cy + 0.22 * base ** 0.9 + 0.12 * look * base
        top = meet + (up - meet) * open_
        bot = meet + (lo - meet) * (0.12 + 0.88 * open_)
        return top, bot

    def to_px(self, x, y):
        return x * self.unit / (CW / SS) + SW / 2, y * self.unit / (CH / SS) + SH / 2

    def shade(self, t, yaw, pitch, pupil, open_, over, rage=0.0, stare=0.0, squint=0.0):
        X, Y = self.X, self.Y
        L, cy = self.L_EYE, self.CY
        widen = 1.0 + 0.13 * over + 0.09 * stare          # stare = lids pulled up, white shows above the iris
        # the upper lid follows the gaze but lags a little behind fast eye movements
        lt = max(-0.4, min(0.4, pitch)) * (1 - 0.6 * over)
        self.pitch += (lt - self.pitch) * 0.35
        self.squint = float(max(0.0, min(1.0, squint)))
        top, bot = self.lids(X, open_, widen)
        dt, db = Y - top, bot - Y
        inside = sm(-0.008, 0.012, dt) * sm(-0.008, 0.012, db) * (np.abs(X) < L)

        # ---------------- eyeball (sphere)
        R, ecy = 1.34, cy + 0.03
        dx, dy = X / R, (Y - ecy) / R
        zz = np.sqrt(np.clip(1 - dx * dx - dy * dy, 1e-4, 1))
        n = np.dstack([dx, dy, zz])
        pitch = pitch - NEUTRAL_PITCH                     # pitch 0 = iris centred in the lid opening = looks AT you
        d = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)], F32)
        e1 = np.array([math.cos(yaw), 0, -math.sin(yaw)], F32)
        e2 = np.cross(d, e1).astype(F32)
        a, b, c = n @ e1, n @ e2, n @ d
        ang = np.arccos(np.clip(c, -1, 1))
        th = np.arctan2(b, a)
        ai = 0.36
        r = ang / ai
        p = pupil * (1 + 0.025 * np.sin(3 * th + 1.3))
        rt = np.clip((r - p) / (1 - p), 0, 1)
        mx = ((th / (2 * math.pi)) % 1.0) * self.iris_tex.shape[1]
        my = rt * (self.iris_tex.shape[0] - 1)
        iris = cv2.remap(self.iris_tex, mx.astype(F32), my.astype(F32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)
        iris *= (1.05 + 0.2 * over)

        lon = np.arctan2(a, c)
        lat = np.arcsin(np.clip(b, -1, 1))
        sx = ((lon / (2 * math.pi) + 0.5) % 1.0) * self.sclera_tex.shape[1]
        sy = (lat / math.pi + 0.5) * (self.sclera_tex.shape[0] - 1)
        sc = cv2.remap(self.sclera_tex, sx.astype(F32), sy.astype(F32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_WRAP)
        rage = float(max(0.0, min(1.0, rage)))
        beat = heartbeat(t, 72 + 78 * rage) if rage > 0.01 else 0.0
        self.beat = beat
        veins, blotch, swollen = sc[..., 0], sc[..., 1], sc[..., 2]
        # capillaries engorge with rage and throb with every heartbeat
        rg = rage * (0.85 + 0.15 * beat)
        veins = veins * (1 - rg) + swollen * rg
        veins = veins * (1 + 0.30 * rage * beat)
        vg = 2.2 + 1.5 * over + 0.3 * rage
        # sclera is never paper-white: warm, slightly pink, darker towards the corners
        sclera = np.broadcast_to(col(.74, .63, .60), (SH, SW, 3)).astype(F32)
        sclera = mix(sclera, col(.80, .46, .44), np.full((SH, SW), 0.28 * rage, F32))   # whole white flushes
        sclera = mix(sclera, col(.86, .44, .44), np.clip(blotch * (0.45 + 0.5 * over + 0.5 * rage), 0, 1))
        # ciliary flush: a red ring of dilated vessels hugging the iris
        flush = np.exp(-((ang / ai - 1.12) / 0.32) ** 2) * rage * (0.75 + 0.25 * beat)
        sclera = mix(sclera, col(.62, .07, .09), np.clip(flush * 0.55, 0, 1))
        # veins are darker than the white (not just redder) so they survive the glyph ramp
        sclera = mix(sclera, col(.24 + 0.12 * rage, .01, .03), np.clip(veins * vg, 0, 1) ** 0.65)
        sclera = sclera * (0.88 + 0.22 * self.skin_n)[..., None]
        sclera = sclera * (0.50 + 0.50 * zz ** 0.7)[..., None]      # ball curvature / ambient occlusion
        # iris sits recessed under the cornea: concave shading, bright on the side away from the light
        icx0, icy0 = R * d[0], ecy + R * d[1]
        irad0 = R * math.sin(ai)
        away = ((X - icx0) * 0.54 + (Y - icy0) * 0.84) / irad0
        iris *= (0.72 + 0.55 * np.clip(0.5 + 0.6 * away, 0, 1))[..., None]
        im = 1 - sm(0.96, 1.04, r)
        eye = sclera * (1 - im)[..., None] + iris * im[..., None]
        pm = 1 - sm(p - 0.025, p + 0.025, r)
        pup = np.broadcast_to(col(.02, .0, .01), eye.shape)
        eye = eye * (1 - pm)[..., None] + pup * pm[..., None]

        # lighting
        Ld = np.array([-0.35, -0.55, 0.76], F32)
        Ld /= np.linalg.norm(Ld)
        diff = np.clip(n @ Ld, 0, 1)
        light = 0.5 + 0.55 * diff
        lidsh = (0.22 + 0.78 * sm(0.0, 0.24, dt)) * (0.55 + 0.45 * sm(0.0, 0.09, db))
        corner = 1 - 0.55 * sm(0.72, 1.0, np.abs(X / L))
        eye = eye * (light * lidsh * corner)[..., None]
        Hh = Ld + np.array([0, 0, 1], F32)
        Hh /= np.linalg.norm(Hh)
        spec = np.clip(n @ Hh, 0, 1) ** 260 * 0.22 * sm(0.0, 0.2, dt)
        # cornea catchlights
        icx, icy = R * d[0], ecy + R * d[1]
        irad = R * math.sin(ai)
        # window reflection on the wet cornea (rounded rectangle, bent by the bulge) + small fill dot
        # the cornea is a smaller sphere in front of the eyeball, so its reflection only travels about half
        # as far as the iris does -> the glint "stays put" while the eye turns (big realism cue)
        gcx, gcy = 0.5 * icx, ecy + 0.5 * (icy - ecy)
        wx = (X - gcx + 0.24 * irad) / 0.085
        wy = (Y - gcy + 0.27 * irad) / 0.10 + 0.25 * wx * wx
        rr = (np.abs(wx) ** 4 + np.abs(wy) ** 4) ** 0.25
        win = 1 - sm(0.75, 1.0, rr)
        win *= 1 - 0.75 * np.exp(-(wx / 0.12) ** 2) * (np.abs(wy) < 0.9)   # window mullion
        g2 = np.exp(-(((X - gcx - 0.30 * irad) / 0.020) ** 2 + ((Y - gcy - 0.34 * irad) / 0.020) ** 2))
        g3 = np.exp(-(((X - gcx + 0.42 * irad) / 0.16) ** 2 + ((Y - gcy + 0.45 * irad) / 0.12) ** 2))
        on_cornea = 1 - sm(1.0, 1.12, np.hypot(X - icx, (Y - icy) * 1.05) / irad)
        glint = (win * 1.05 + g2 * 0.55 + g3 * 0.15) * sm(0.0, 0.10, dt) * (0.30 + 0.70 * on_cornea)
        eye = eye + (spec + glint)[..., None] * col(1, .93, .92)
        # caruncle + tear film line (wet meniscus sparkles a little)
        car = np.exp(-(((X + L * 0.94) / 0.10) ** 2 + ((Y - cy - 0.06) / 0.09) ** 2))
        eye = mix(eye, col(.78, .28, .32), np.clip(car * 1.2, 0, 1))
        tear = np.exp(-((db - 0.012) / 0.010) ** 2) * (1 - sm(0.8, 1.0, np.abs(X / L)))
        tear *= (0.35 + 0.9 * self.skin_fine * (0.7 + 0.3 * math.sin(t * 1.7))) * (1 + 0.6 * rage)
        eye = eye + (tear * 0.55)[..., None] * col(1, .82, .82)

        # ---------------- skin, lids, wrinkles
        ot, ob = top - Y, Y - bot                       # distances outside lids
        wn = self.wrinkle_n
        skin = np.broadcast_to(col(.20, .045, .06), eye.shape).astype(F32)
        tone = 0.65 + 0.7 * self.skin_n + 0.25 * (self.skin_fine - 0.5)
        lidband = sm(0.0, 0.05, ot) * (1 - sm(0.20, 0.30, ot))
        under = sm(0.04, 0.10, ob) * (1 - sm(0.30, 0.45, ob))
        wr_up = 0.5 + 0.5 * np.sin(ot * 70 + wn * 22 + 3 * self.skin_n)
        wr_lo = 0.5 + 0.5 * np.sin(ob * 55 + wn * 26 + 3 * self.skin_n)
        wr = np.where(ot > 0, wr_up, wr_lo) ** 2 * (0.4 + 0.6 * self.skin_n)
        skin = skin * tone[..., None]
        skin = mix(skin, col(.72, .30, .31), lidband * 0.9)
        skin = mix(skin, col(.55, .22, .25), under * 0.6)
        skin = skin * (0.75 + 0.45 * wr)[..., None]
        crease = np.exp(-((ot - 0.31 - 0.04 * wn) / 0.03) ** 2)
        skin = skin * (1 - 0.75 * crease)[..., None]
        brow_lit = sm(0.33, 0.45, ot) * (1 - sm(0.6, 0.95, ot))
        skin = mix(skin, col(.48, .16, .18) * (0.6 + 0.8 * self.skin_n[..., None]), brow_lit * 0.5)
        margin = np.exp(-(np.minimum(np.abs(ot), np.abs(ob)) / 0.028) ** 2)
        skin = mix(skin, col(.80, .30, .32), margin * 0.8)
        skin = skin * (0.25 + 1.0 * self.skin_n ** 1.6)[..., None]
        out_fade = sm(0.9, 1.25, np.abs(X / L) + 0.25 * np.abs(Y))
        skin = skin * (1 - 0.5 * out_fade)[..., None]
        img = skin * (1 - inside)[..., None] + eye * inside[..., None]

        # ---------------- lashes
        lash = np.zeros((SH, SW), np.uint8)
        NU = 150
        xs_root = np.linspace(-0.93 * L, 0.92 * L, NU)
        tops, bots = self.lids(xs_root, open_, widen)
        for k, x0 in enumerate(xs_root):
            ra, rb, rc, rd = self.lash_seed[k]
            s = x0 / L
            ln = (0.15 + 0.12 * ra) * (1 - s * s) ** 0.35 * (0.85 + 0.15 * open_)
            angb = -math.pi / 2 + 0.95 * s + 0.25 * (rb - 0.5)
            dxl, dyl = math.cos(angb), math.sin(angb)
            px, py = -dyl, dxl
            curl = (0.35 + 0.3 * rc) * (1 if s >= -0.1 else -0.6)
            pts = []
            for u in np.linspace(0, 1, 6):
                xx = x0 + ln * (u * dxl + curl * u * u * px * 0.5) + 0.01 * (rd - 0.5)
                yy = tops[k] - 0.006 + ln * (u * dyl + curl * u * u * py * 0.5) * (0.4 + 0.6 * open_)
                pts.append(self.to_px(xx, yy))
            clump = 0.5 + 0.5 * math.sin(k * 0.9 + 2.0 * rd)       # lashes grow in little clumps
            cv2.polylines(lash, [np.array(pts, np.float32).round().astype(np.int32)], False,
                          int(170 + 85 * clump), 2 if abs(s) < 0.8 else 1, cv2.LINE_AA)
        xs_lo = np.linspace(-0.8 * L, 0.88 * L, 40)
        _, bl = self.lids(xs_lo, open_, widen)
        for k, x0 in enumerate(xs_lo):
            ra, rb, _, _ = self.lash_seed[NU + k]
            s = x0 / L
            ln = (0.05 + 0.05 * ra) * (1 - s * s) ** 0.4
            angb = math.pi / 2 - 0.9 * s + 0.3 * (rb - 0.5)
            p0 = self.to_px(x0, bl[k] + 0.012)
            p1 = self.to_px(x0 + ln * math.cos(angb), bl[k] + 0.012 + ln * math.sin(angb))
            cv2.line(lash, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 170, 1, cv2.LINE_AA)
        la = lash.astype(F32)[..., None] / 255.0
        img = img * (1 - la) + col(.03, .005, .01) * la
        # thin bright rim the lashes sit against
        return np.clip(img, 0, 1.5).astype(F32), (icx, icy, irad)

    def compose(self, img, t, glitch, over, tilt=-0.035):
        if not hasattr(self, "_post"):
            post = (self.vign * self.scan)[..., 0]
            self._post = cv2.merge([post, post, post])
        M = cv2.getRotationMatrix2D((SW / 2, SH / 2), math.degrees(tilt), 1.0)
        img = cv2.warpAffine(img, M, (SW, SH), borderMode=cv2.BORDER_REFLECT)
        cell = cv2.resize(img, (COLS, ROWS), interpolation=cv2.INTER_AREA)
        mx_ = cell.max(axis=2)
        perc = cell @ np.array([0.45, 0.45, 0.10], F32)      # RGB: dark-red veins read darker than the white
        lum = 0.55 * mx_ + 0.45 * np.maximum(perc, 0.55 * mx_)
        blur = cv2.GaussianBlur(lum, (0, 0), 1.4)
        lum = np.clip(lum + 0.9 * (lum - blur), 0, 1)
        flick = np.random.rand(ROWS, COLS).astype(F32)
        lv = np.clip(lum ** 1.05 + (self.cell_grain - 0.5) * 0.09 + (flick - 0.5) * 0.04, 0, 1)
        idx = self.lut[(lv * 255).astype(np.int32)]
        tint = np.clip(cell / (lum[..., None] * 0.6 + 0.25), 0, 1.6) * (0.82 * 1.75)
        glyph = self.atlas[idx].transpose(0, 2, 1, 3).reshape(H_PX, W_PX)
        colr = cv2.resize(tint, (W_PX, H_PX), interpolation=cv2.INTER_NEAREST)
        out = cv2.multiply(colr, cv2.merge([glyph, glyph, glyph]))
        under = cv2.resize(img, (W_PX, H_PX), interpolation=cv2.INTER_LINEAR)
        out = cv2.scaleAdd(under, 0.2, out)
        small = cv2.resize(out, (W_PX // 4, H_PX // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (W_PX, H_PX))
        out = cv2.scaleAdd(bloom, 0.45 + 0.35 * over, out)
        # chromatic aberration -> red / cyan fringes (channel order is RGB here)
        sh = 2 + int(3 * over + 6 * glitch)
        r, g, b = cv2.split(out)
        Mr = np.float32([[1, 0, sh], [0, 1, 0]])
        Mc = np.float32([[1, 0, -sh], [0, 1, 0]])
        r = cv2.warpAffine(r, Mr, (W_PX, H_PX), borderMode=cv2.BORDER_WRAP)
        g = cv2.warpAffine(g, Mc, (W_PX, H_PX), borderMode=cv2.BORDER_WRAP)
        b = cv2.warpAffine(b, Mc, (W_PX, H_PX), borderMode=cv2.BORDER_WRAP)
        if over > 0:
            r = r * (1 + 0.25 * over)
        out = cv2.merge([b, g, r])                     # -> BGR
        if glitch > 0.02:
            for _ in range(int(2 + 10 * glitch)):
                y0 = random.randint(0, H_PX - 8)
                hgt = random.randint(4, int(18 + 60 * glitch))
                out[y0:y0 + hgt] = np.roll(out[y0:y0 + hgt], random.randint(-40, 40), axis=1)
                if random.random() < 0.4:
                    out[y0:y0 + hgt, :, 2] *= 1.6
        out = cv2.multiply(out, self._post, scale=255.0)
        return cv2.convertScaleAbs(out)                # clip to 0..255 uint8


# ----------------------------------------------------------------- cursor
class _P(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _WP(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class Cursor:
    def __init__(self):
        self.mode = None
        sysname = platform.system()
        try:
            if sysname == "Darwin":
                cg = ctypes.cdll.LoadLibrary(
                    "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
                cf = ctypes.cdll.LoadLibrary(
                    "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
                cg.CGEventCreate.restype = ctypes.c_void_p
                cg.CGEventCreate.argtypes = [ctypes.c_void_p]
                cg.CGEventGetLocation.restype = _P
                cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
                cf.CFRelease.argtypes = [ctypes.c_void_p]
                self.cg, self.cf, self.mode = cg, cf, "mac"
            elif sysname == "Windows":
                self.u32 = ctypes.windll.user32
                try:
                    self.u32.SetProcessDPIAware()
                except Exception:
                    pass
                self.mode = "win"
        except Exception:
            self.mode = None

    def get(self):
        if self.mode == "mac":
            ev = self.cg.CGEventCreate(None)
            if not ev:
                return None
            p = self.cg.CGEventGetLocation(ev)
            self.cf.CFRelease(ev)
            return p.x, p.y
        if self.mode == "win":
            p = _WP()
            self.u32.GetCursorPos(ctypes.byref(p))
            return float(p.x), float(p.y)
        return None


# ----------------------------------------------------------------- camera
class Camera(threading.Thread):
    """Looks for the biggest face in the picture. Frames stay in memory and are dropped right away."""

    MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_detection_yunet_2023mar.onnx")

    def __init__(self, source=0):
        super().__init__(daemon=True)
        self.source = source
        self.face = None              # (x 0..1, y 0..1, width 0..1, time)
        self.error = None
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error = "camera is not available (check the permission of your terminal)"
            return
        try:
            det, size = None, None
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    self.error = "camera stopped"
                    break
                h, w = frame.shape[:2]
                k = 480 / w
                small = cv2.resize(frame, (480, max(1, round(h * k))))
                if det is None or size != small.shape:
                    size = small.shape
                    det = cv2.FaceDetectorYN.create(self.MODEL, "", (size[1], size[0]), 0.75)
                _, faces = det.detect(small)
                if faces is not None and len(faces):
                    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4]
                    self.face = (float((x + fw / 2) / size[1]), float((y + fh * 0.4) / size[0]),
                                 float(fw / size[1]), time.time())
                time.sleep(0.02)
        except cv2.error as e:
            self.error = f"face detector failed: {e}"
        finally:
            cap.release()

    def target(self, now):
        """Face position in scene units, mirrored like a person standing in front of the eye."""
        f = self.face
        if f is None or now - f[3] > 1.0:
            return None, False
        return (-(f[0] - 0.5) * 2.4, (f[1] - 0.5) * 1.4), f[2] > 0.35


# ----------------------------------------------------------------- behaviour
def blink_curve(dt):
    """Human blink: lid snaps shut in ~80 ms, opens slower (~180 ms). None when finished."""
    if dt < 0.08:
        x = dt / 0.08
        return 1 - x * x * (3 - 2 * x)
    if dt < 0.11:
        return 0.0
    if dt < 0.29:
        x = (dt - 0.11) / 0.18
        return (x * x * (3 - 2 * x)) ** 0.8
    return None


def micro(st, now, yaw, pitch):
    """Fixational eye movement: tremor + tiny microsaccades every ~0.3-1.2 s."""
    if now > getattr(st, "_ms_next", 0.0):
        st._ms_next = now + random.uniform(0.3, 1.2)
        st._ms = (random.gauss(0, 0.012), random.gauss(0, 0.009))
    ms = getattr(st, "_ms", (0.0, 0.0))
    tr = 0.0025
    return yaw + ms[0] + random.uniform(-tr, tr), pitch + ms[1] + random.uniform(-tr, tr)


class Gaze:
    """Human gaze dynamics.
    saccade  -> ballistic jump that overshoots ~9 % and settles back (glissade), big jumps often trigger a blink
    pursuit  -> smooth, slightly lagging follow
    """

    def __init__(self):
        self.yaw = self.pitch = 0.0
        self.ty = self.tp = 0.0
        self.ov, self.ov_until = (0.0, 0.0), 0.0

    def look(self, now, ty, tp, pursuit=False):
        jump = math.hypot(ty - self.ty, tp - self.tp)
        self.ty, self.tp = ty, tp
        if not pursuit and jump > 0.06:
            self.ov = ((ty - self.yaw) * 0.09, (tp - self.pitch) * 0.09)
            self.ov_until = now + 0.06
            return jump > 0.32 and random.random() < 0.6      # -> caller should blink
        return False

    def step(self, now, dt, pursuit=False, rate=None):
        oy, op = self.ov if now < self.ov_until else (0.0, 0.0)
        k = 1 - math.exp(-dt * (rate or (14 if pursuit else 42)))
        self.yaw += (self.ty + oy - self.yaw) * k
        self.pitch += (self.tp + op - self.pitch) * k
        return micro(self, now, self.yaw, self.pitch)


class Brain:
    def __init__(self):
        self.gz = Gaze()
        self.pupil = 0.55
        self.over = 0.0
        self.rage = 0.0
        self.stare = 0.0          # lids pulled wide (startle)
        self.squint = 0.0         # lower lid up (scrutinising)
        self.startle = 0.0
        self.force_over = False
        self.glitch = 0.0
        self.blink_t = -1.0
        self.blink_q = []
        self.next_blink = time.time() + random.uniform(2, 5)
        self.next_sacc = 0.0
        self.last_move = 0.0
        self.last_cur = None
        self.was_over = False

    def blink(self, now):
        if self.blink_t < 0:
            self.blink_t = now

    def update(self, now, dt, cur_scene, hot):
        moved = False
        if cur_scene is not None:
            if self.last_cur is None or abs(cur_scene[0] - self.last_cur[0]) + abs(cur_scene[1] - self.last_cur[1]) > 0.003:
                moved = True
            self.last_cur = cur_scene
        still_for = now - self.last_move
        if moved:
            if still_for > 4.0:                                   # something moves after a long calm -> startle
                self.startle = 1.0
                self.blink_q.append(now + 0.35)
            self.last_move = now
            still_for = 0.0
        near = cur_scene is not None and math.hypot(*cur_scene) < 1.7
        # a still cursor right in front of the eye keeps being watched (and scrutinised); far / gone -> wander
        idle = cur_scene is None or (still_for > 2.5 and not near) or still_for > 9.0
        if not idle:
            ty = max(-0.55, min(0.55, math.atan2(cur_scene[0], 1.6)))
            tp = max(-0.36, min(0.36, math.atan2(cur_scene[1], 1.9)))
            self.gz.look(now, ty, tp, pursuit=True)
        elif now > self.next_sacc:
            if self.gz.look(now, random.uniform(-0.4, 0.4), random.uniform(-0.2, 0.22)):
                self.blink_q.append(now + 0.01)
            self.next_sacc = now + random.uniform(0.6, 2.4)
        yaw, pitch = self.gz.step(now, dt, pursuit=not idle)
        # overdrive / rage
        target_over = 1.0 if (hot or self.force_over) else 0.0
        self.over += (target_over - self.over) * (1 - math.exp(-dt * (9 if target_over else 3)))
        if self.was_over and self.over < 0.4:                     # rage released -> relieved double blink
            self.blink_q += [now + 0.15, now + 0.5]
        self.was_over = self.over > 0.5
        self.rage += ((1.0 if self.over > 0.5 else 0.0) - self.rage) * (1 - math.exp(-dt * (0.45 if self.over > 0.5 else 0.15)))
        # startle decays, squint builds while a still cursor is examined
        self.startle = max(0.0, self.startle - dt * 1.1)
        sq_t = 0.65 if (not idle and still_for > 1.5 and self.over < 0.3) else 0.0
        self.squint += (sq_t - self.squint) * (1 - math.exp(-dt * (1.2 if sq_t else 4)))
        self.stare = self.startle
        # pupil: hippus, constricts in overdrive, dilates on startle
        hippus = 0.035 * math.sin(now * 0.9) + 0.02 * math.sin(now * 2.3 + 1)
        tp = 0.56 + hippus - 0.30 * self.over + 0.16 * self.startle - 0.05 * self.squint
        if cur_scene is not None and not idle:
            tp -= 0.06 * max(0.0, 1 - math.hypot(*cur_scene) / 1.5)
        self.pupil += (tp - self.pupil) * (1 - math.exp(-dt * (9 if self.startle > 0.5 else 5)))
        # blink
        if self.blink_q and now >= self.blink_q[0] and self.blink_t < 0:
            self.blink_q.pop(0)
            self.blink_t = now
        if now > self.next_blink and self.blink_t < 0:
            self.blink_t = now
            self.next_blink = now + random.uniform(2.5, 6.5) * (0.5 if self.over > 0.5 else 1)
        open_ = 1.0
        if self.blink_t >= 0:
            open_ = blink_curve(now - self.blink_t)
            if open_ is None:
                self.blink_t, open_ = -1, 1.0
        # glitch
        self.glitch = max(0.0, self.glitch - dt * 2.5)
        if random.random() < dt * (0.25 + 5 * self.over):
            self.glitch = random.uniform(0.25, 0.9) * (0.5 + self.over)
        return yaw, pitch, self.pupil, max(0.0, open_), self.over, min(1.0, self.glitch)


# ----------------------------------------------------------------- runners
def hud_lines(fps, hooked, mx, my, yaw, pitch, pupil, over, source="Cursor"):
    tag = "  [OVERDRIVE]" if over > 0.5 else ""
    return [
        f"[ENGINE] Eye - Crimson :: 3D Spherical Ink ASCII ({COLS * ROWS:,} glyphs)",
        f"[SHADER] Gothic 3-Tone Xerox Ramp | {fps:5.1f} FPS | {source}: {'ON' if hooked else 'OFF'}",
        f"[MOUSE]  x={int(mx):04d} y={int(my):04d} | yaw={yaw:+.2f} pitch={pitch:+.2f} | pupil={pupil:.2f}{tag}",
    ]


def run_window(camera=None):
    if platform.system() == "Windows":
        os.system("")
    eye, brain, cursor = Eye(), Brain(), Cursor()
    cam = Camera(camera) if camera is not None else None
    if cam:
        cam.start()
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    local = {"pos": None}

    def on_mouse(ev, x, y, flags, _):
        local["pos"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            brain.blink(time.time())

    cv2.setMouseCallback(WIN, on_mouse)
    print("\n".join(hud_lines(0, cursor.mode is not None, 0, 0, 0, 0, 0, 0)))
    last = time.time()
    fps, hud_t, full = 0.0, 0.0, False
    iris = (0.0, 0.0, 0.45)
    while True:
        now = time.time()
        dt = max(1e-3, min(0.1, now - last))
        last = now
        cur_scene, hot, mx, my = None, False, 0, 0
        g = cursor.get()
        rect = None
        try:
            rect = cv2.getWindowImageRect(WIN)
        except Exception:
            pass
        if g is not None and rect and rect[2] > 0:
            mx, my = g
            wx, wy, ww, wh = rect
            sx = ww / W_PX
            cur_scene = ((mx - wx - ww / 2) / (sx * H_PX / 2), (my - wy - wh / 2) / (sx * H_PX / 2))
        elif local["pos"] is not None:
            mx, my = local["pos"]
            cur_scene = ((mx - W_PX / 2) / (H_PX / 2), (my - H_PX / 2) / (H_PX / 2))
        if cur_scene is not None:
            hot = math.hypot(cur_scene[0] - iris[0], cur_scene[1] - iris[1]) < iris[2] * 0.9
        if cam:
            if cam.error:
                sys.stdout.write(f"[CAMERA] {cam.error}, following the cursor instead\n\n\n")
                cam = None
            else:
                cur_scene, close = cam.target(now)       # nobody in the picture -> the eye looks around
                hot = hot or close
        yaw, pitch, pupil, open_, over, glitch = brain.update(now, dt, cur_scene, hot)
        img, iris = eye.shade(now, yaw, pitch, pupil, open_, over, brain.rage, brain.stare, brain.squint)
        frame = eye.compose(img, now, glitch, over)
        cv2.imshow(WIN, frame)
        fps = fps * 0.9 + 0.1 / dt
        if now - hud_t > 0.12:
            hud_t = now
            hooked = cur_scene is not None if cam else (cursor.mode is not None or local["pos"] is not None)
            l = hud_lines(fps, hooked, mx, my, yaw, pitch, pupil, over, "Face" if cam else "Cursor")
            sys.stdout.write("\x1b[2A\r\x1b[K" + l[1] + "\n\r\x1b[K" + l[2] + "\n")
            sys.stdout.flush()
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            brain.blink(now)
        if k == ord("o"):
            brain.force_over = not brain.force_over
        if k == ord("g"):
            brain.glitch = 1.0
        if k == ord("f"):
            full = not full
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
        try:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
    if cam:
        cam.running = False
        cam.join(2)
    cv2.destroyAllWindows()


def run_record(path, seconds, fps=30):
    eye, brain = Eye(), Brain()
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W_PX, H_PX))
    n = int(seconds * fps)
    random.seed(3)
    for i in range(n):
        t = i / fps
        now = 1000 + t
        # scripted cursor: wander around, then dive onto the pupil (overdrive), then leave
        if t < 0.4 * seconds:
            cur = (1.3 * math.sin(t * 1.1), 0.7 * math.sin(t * 1.7 + 0.5))
        elif t < 0.7 * seconds:
            cur = (0.03 * math.sin(t * 9), 0.03 * math.cos(t * 7))
        else:
            cur = (-1.2 + 0.4 * math.sin(t), 0.6 * math.cos(t * 1.3))
        hot = 0.4 * seconds <= t < 0.7 * seconds
        if abs(t - 0.2 * seconds) < 1 / fps:
            brain.blink(now)
        yaw, pitch, pupil, open_, over, glitch = brain.update(now, 1 / fps, cur, hot)
        img, _ = eye.shade(now, yaw, pitch, pupil, open_, over, brain.rage, brain.stare, brain.squint)
        vw.write(eye.compose(img, now, glitch, over))
    vw.release()
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Eye - Crimson")
    ap.add_argument("--record", help="render an mp4 offscreen instead of opening a window")
    ap.add_argument("--seconds", type=float, default=14)
    ap.add_argument("--still", help="save one PNG frame and exit")
    ap.add_argument("--camera", nargs="?", const="0", metavar="N",
                    help="follow a face instead of the cursor; N is the camera number (default 0)")
    a = ap.parse_args()
    if a.still:
        e = Eye()
        im, _ = e.shade(0, 0.25, -0.08, 0.5, 1.0, 0.0)
        cv2.imwrite(a.still, e.compose(im, 0, 0, 0))
    elif a.record:
        run_record(a.record, a.seconds)
    else:
        run_window(int(a.camera) if a.camera and a.camera.isdigit() else a.camera)
