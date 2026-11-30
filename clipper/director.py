"""
director - the auto-editor. Looks at what's on screen and decides the 9:16 shot second by second.

For each ~2s window of a clip it works out:
  scene   which stream scene is live (ableton / framed cam / full cam), from the pixels
  talk    is the streamer talking (from whisper word timings)
  chat    is chat popping off right now
  focus   where in Ableton things are changing (notes drawn, knobs turned, clips moved)

Then it turns that into shots:
  ableton + talking   -> cam big on top, Ableton under it
  ableton + music     -> cam strip on top, Ableton takes most of the frame, zoomed on the action
  chat popping        -> a live chat panel slides in between
  cam scenes          -> 9:16 crop that follows whoever's moving
and cuts between them, holding each shot at least ~4s so it never feels jumpy.
"""
import math
import re
import subprocess

import cv2
import numpy as np

OW, OH = 1080, 1920
WIN = 2.0           # analysis window (s)
MIN_SHOT = 4.0      # shortest shot before we allow a cut
SMALL_W = 960       # analysis resolution
BG = "0x0d0d0d"


def even(v):
    return max(2, int(round(v / 2)) * 2)


# ------------------------------------------------------------------ frame reading

def read_frames(path, t_in, dur, fps=4.0):
    fps = min(fps, 700 / max(dur, 1))
    cap = cv2.VideoCapture(str(path))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, t_in) * 1000)
    frames, next_t = [], 0.0
    sh = int(round(SMALL_W * src_h / src_w))
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - t_in
        if t > dur:
            break
        if t + 1e-3 < next_t:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        frames.append((max(0.0, t), cv2.resize(fr, (SMALL_W, sh), interpolation=cv2.INTER_AREA)))
        next_t += 1 / fps
    cap.release()
    return frames, src_w, src_h


def px(box, w, h):
    x, y, bw, bh = box
    return [int(x * w), int(y * h), max(2, int(bw * w)), max(2, int(bh * h))]


# ------------------------------------------------------------------ scene detection

def classify(fr, prof):
    h, w = fr.shape[:2]
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    # framed cam: black bars down both sides (guest cam, room cam)
    l = v[int(.12 * h):int(.85 * h), :int(.04 * w)].mean()
    r = v[int(.12 * h):int(.85 * h), int(.96 * w):].mean()
    if l < 25 and r < 25 and "framed" in prof["scenes"]:
        return "framed"
    sc = prof["scenes"].get("ableton")
    if sc:
        x, y, bw, bh = px(sc["daw"], w, h)
        reg = hsv[y:y + bh, x:x + bw]
        gray = ((reg[..., 1] < 40) & (reg[..., 2] > 30) & (reg[..., 2] < 210)).mean()
        if gray > 0.6:
            return "ableton"
    return "fullcam"


# ------------------------------------------------------------------ motion maps

def motion_masks(frames, box):
    """Per frame: where pixels changed inside box, minus playheads/cursor lines and full-view scrolls."""
    h, w = frames[0][1].shape[:2]
    x, y, bw, bh = px(box, w, h)
    out, prev = [], None
    for t, fr in frames:
        g = cv2.cvtColor(fr[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY)
        m = np.zeros(g.shape, np.float32)
        if prev is not None and prev.shape == g.shape:
            d = (cv2.absdiff(g, prev) > 18).astype(np.uint8)
            if d.mean() > 0.2:          # scene cut / camera switch - not real motion
                d[:] = 0
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(d, np.ones((3, 3), np.uint8)), 8)
            for i in range(1, n):
                cx, cy, cw, ch, area = st[i]
                if area < 10:
                    continue
                if cw <= 6 and ch >= 4 * cw:      # playhead / vertical line sweeping
                    continue
                if area > 0.35 * bw * bh:         # whole view scrolled or switched
                    continue
                m[lab == i] = 1
        prev = g
        out.append((t, m))
    return out


def heat_stats(maps, a, b):
    """Weighted centre + 10-90% spread of activity between a and b (relative to box, 0-1)."""
    acc = None
    for t, m in maps:
        if a <= t < b:
            acc = m.copy() if acc is None else acc + m
    if acc is None or acc.sum() < 25:
        return None
    hh, ww = acc.shape
    xs, ys = acc.sum(0), acc.sum(1)
    def pct(arr, q):
        c = np.cumsum(arr) / arr.sum()
        return float(np.searchsorted(c, q))
    return dict(cx=pct(xs, .5) / ww, cy=pct(ys, .5) / hh,
                x0=pct(xs, .1) / ww, x1=pct(xs, .9) / ww,
                y0=pct(ys, .1) / hh, y1=pct(ys, .9) / hh, mass=float(acc.sum()))


def subject_x(maps, a, b, default):
    st = heat_stats(maps, a, b)
    return st["cx"] if st and st["mass"] > 200 else default


# ------------------------------------------------------------------ crop maths (source pixels)

def crop_for(box_px_, aspect, cx=0.5, cy=0.5, zoom=1.0):
    """Biggest window of `aspect` (w/h) inside box, zoomed, centred on (cx,cy) in box units."""
    x, y, bw, bh = box_px_
    if bw / bh > aspect:
        wh, ww = bh, bh * aspect
    else:
        ww, wh = bw, bw / aspect
    ww, wh = ww / zoom, wh / zoom
    left = min(max(x, x + cx * bw - ww / 2), x + bw - ww)
    top = min(max(y, y + cy * bh - wh / 2), y + bh - wh)
    return [even(ww), even(wh), even(left), even(top)]


# ------------------------------------------------------------------ planning

def plan(src, t_in, dur, prof, words_rel, chat_rel):
    frames, sw, sh = read_frames(src, t_in, dur)
    if not frames:
        return [], []
    sc_ab = prof["scenes"].get("ableton")
    cam_maps = {k: motion_masks(frames, s["cam"]) for k, s in prof["scenes"].items()}
    daw_maps = motion_masks(frames, sc_ab["daw"]) if sc_ab else []

    n = max(1, math.ceil(dur / WIN - 0.25))
    chat_n = [sum(1 for t in chat_rel if i * WIN - 1 <= t < (i + 1) * WIN + 1) for i in range(n)]
    base = max(1.0, float(np.median(chat_n)) if chat_n else 1.0)
    wins = []
    for i in range(n):
        a, b = i * WIN, min(dur, (i + 1) * WIN)
        fr = [f for t, f in frames if a <= t < b] or [frames[min(len(frames) - 1, int(i * len(frames) / n))][1]]
        scenes = [classify(f, prof) for f in fr[:: max(1, len(fr) // 3)]]
        scene = max(set(scenes), key=scenes.count)
        spoken = sum(min(b, w1) - max(a, w0) for w0, w1, _ in words_rel if w1 > a and w0 < b)
        wins.append(dict(a=a, b=b, scene=scene, talk=spoken / max(.1, b - a) > 0.3,
                         chat=chat_n[i] >= max(4, 2.2 * base)))

    # hysteresis: talk/chat must hold 2 windows to flip (stops flicker)
    for key in ("talk", "chat"):
        state = wins[0][key]
        for i, w in enumerate(wins):
            if w[key] != state and (i + 1 >= len(wins) or wins[i + 1][key] == w[key]):
                state = w[key]
            w[key] = state

    # merge into shots
    shots = []
    for w in wins:
        k = (w["scene"], w["talk"] if w["scene"] == "ableton" else False, w["chat"])
        if shots and shots[-1]["key"] == k:
            shots[-1]["b"] = w["b"]
        else:
            shots.append(dict(key=k, a=w["a"], b=w["b"]))
    # absorb shots that are too short into the previous one (scene changes always allowed)
    merged = []
    for s in shots:
        if merged and s["b"] - s["a"] < MIN_SHOT and s["key"][0] == merged[-1]["key"][0]:
            merged[-1]["b"] = s["b"]
        else:
            merged.append(s)
    shots = merged

    # split long ableton shots when the action moves somewhere else in the DAW
    final = []
    for s in shots:
        if s["key"][0] != "ableton":
            final.append(s)
            continue
        cur = dict(s, b=s["a"])
        last_c = None
        t = s["a"]
        while t < s["b"] - 1e-6:
            e = min(s["b"], t + WIN)
            st = heat_stats(daw_maps, t, e)
            moved = (st and last_c is not None and abs(st["cx"] - last_c) > 0.28
                     and cur["b"] - cur["a"] >= MIN_SHOT and s["b"] - t >= MIN_SHOT)
            if moved:
                final.append(cur)
                cur = dict(s, a=t, b=t)
            if st:
                last_c = st["cx"] if last_c is None or moved else 0.7 * last_c + 0.3 * st["cx"]
            cur["b"] = e
            t = e
        final.append(cur)

    # turn each shot into concrete crops
    out = []
    for s in final:
        scene, talk, chat = s["key"]
        sc = prof["scenes"][scene]
        cam_box = px(sc["cam"], sw, sh)
        sx = subject_x(cam_maps[scene], s["a"], s["b"], sc.get("subject_x", 0.5))
        panels, chat_rect, cap_y, label = [], None, 1250, scene
        if scene == "ableton":
            cam_h = (640 if chat else 720) if talk else (420 if chat else 470)
            chat_h = 300 if chat else 0
            daw_h = OH - cam_h - chat_h
            panels.append(dict(crop=crop_for(cam_box, OW / cam_h, sx, sc.get("subject_y", 0.5)), y=0, h=cam_h))
            st = heat_stats(daw_maps, s["a"], s["b"])
            zoom, cx, cy = 1.0, 0.5, 0.45
            if st:
                cx, cy = st["cx"], st["cy"]
                spread_w, spread_h = st["x1"] - st["x0"], st["y1"] - st["y0"]
                daw_box = px(sc["daw"], sw, sh)
                full = crop_for(daw_box, OW / daw_h)
                fw, fh = full[0] / daw_box[2], full[1] / daw_box[3]
                if spread_w * 1.4 < fw / 1.6 and spread_h * 1.4 < fh / 1.6:
                    zoom = 1.6
            panels.append(dict(crop=crop_for(px(sc["daw"], sw, sh), OW / daw_h, cx, cy, zoom),
                               y=cam_h + chat_h, h=daw_h))
            if chat:
                chat_rect = (cam_h, chat_h)
            cap_y = cam_h + chat_h if chat else cam_h
            label = ("CAM+DAW" if talk else "DAW") + (" zoom" if zoom > 1 else "") + (" +CHAT" if chat else "")
        else:
            panels.append(dict(crop=crop_for(cam_box, OW / OH, sx, 0.5), y=0, h=OH))
            if chat:
                chat_rect = (1380, 300)
            cap_y = 1480 if not chat else 1300
            label = ("CAM" if scene == "fullcam" else "ROOM/GUEST CAM") + (" +CHAT" if chat else "")
        out.append(dict(a=s["a"], b=s["b"], panels=panels, chat_rect=chat_rect, cap_y=cap_y,
                        label=label, overlay=scene != "ableton"))
    return out, (sw, sh)


# ------------------------------------------------------------------ rendering

def render_shots(src, t_in, shots, work, idx, run):
    parts = []
    for j, s in enumerate(shots):
        d = s["b"] - s["a"]
        if d < 0.05:
            continue
        g, last = [], "[1:v]"
        n = len(s["panels"])
        g.append(f"[0:v]split={n}" + "".join(f"[s{k}]" for k in range(n)) if n > 1 else "[0:v]null[s0]")
        for k, p in enumerate(s["panels"]):
            cw, ch, cx, cy = p["crop"]
            g.append(f"[s{k}]crop={cw}:{ch}:{cx}:{cy},scale={OW}:{p['h']},setsar=1[p{k}]")
            g.append(f"{last}[p{k}]overlay=0:{p['y']}[o{k}]")
            last = f"[o{k}]"
        if s["chat_rect"] and s["overlay"]:
            y, h = s["chat_rect"]
            g.append(f"{last}drawbox=x=40:y={y}:w={OW - 80}:h={h}:color=black@0.6:t=fill[ob]")
            last = "[ob]"
        g.append(f"{last}format=yuv420p[v]")
        part = work / f"shot_{idx:02d}_{j:02d}.mp4"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t_in + s['a']:.3f}", "-t", f"{d:.3f}", "-i", src,
             "-f", "lavfi", "-t", f"{d:.3f}", "-i", f"color=c={BG}:s={OW}x{OH}:r=30",
             "-filter_complex", ";".join(g), "-map", "[v]", "-an", "-r", "30",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", part])
        parts.append(part)
    lst = work / f"shots_{idx:02d}.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    silent = work / f"silent_{idx:02d}.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent])
    for p in parts:
        p.unlink(missing_ok=True)
    return silent


# ------------------------------------------------------------------ chat panel (ASS events)

def _ass_t(t):
    cs = int(round(max(0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _bgr(hexcol):
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", hexcol or "")
    if not m:
        return "&H00B4E1FF&"
    r, g, b = m.group(1)[:2], m.group(1)[2:4], m.group(1)[4:]
    return f"&H00{b}{g}{r}&"


def chat_events(shots, msgs_rel):
    """msgs_rel: list of (t, name, color, text) relative to clip start."""
    ev = []
    for s in shots:
        if not s["chat_rect"]:
            continue
        y, h = s["chat_rect"]
        pts = [s["a"]] + [m[0] for m in msgs_rel if s["a"] < m[0] < s["b"]] + [s["b"]]
        for i in range(len(pts) - 1):
            t0, t1 = pts[i], pts[i + 1]
            if t1 - t0 < 0.05:
                continue
            shown = [m for m in msgs_rel if m[0] <= t0 + 1e-3 and m[0] > t0 - 25][-4:]
            if not shown:
                continue
            lines = []
            for _, name, col, txt in shown:
                txt = re.sub(r"[{}\\]", "", txt)[:38]
                name = re.sub(r"[{}\\]", "", name)[:16]
                lines.append(f"{{\\c{_bgr(col)}\\b1}}{name}{{\\c&H00FFFFFF&\\b0}}  {txt}")
            ev.append(f"Dialogue: 1,{_ass_t(t0)},{_ass_t(t1)},Chat,,0,0,0,,"
                      f"{{\\an7\\pos(70,{y + 22})\\q2}}" + "\\N".join(lines))
    return ev
