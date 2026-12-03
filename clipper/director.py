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
        # hard edge where the left column meets Ableton (holds even when the arrangement is full of coloured clips)
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rows = slice(int(.1 * h), int(.95 * h))
        sx = sc["daw"][0]
        left = g[rows, int((sx - .016) * w):int((sx - .008) * w)].mean(1)
        right = g[rows, int((sx + .004) * w):int((sx + .012) * w)].mean(1)
        seam = float((np.abs(left - right) > 20).mean())
        if gray > 0.6 or (seam > 0.45 and gray > 0.2):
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


# ------------------------------------------------------------------ faces

_hog = None


def faces_in(frames, box, a, b, n=6):
    """Face centres (cx, cy, size) in box units, from up to n frames between a and b. Empty if dlib missing."""
    global _hog
    try:
        import dlib
        if _hog is None:
            _hog = dlib.get_frontal_face_detector()
    except Exception:
        return []
    sel = [f for t, f in frames if a <= t < b]
    if not sel:
        return []
    sel = sel[:: max(1, len(sel) // n)][:n]
    out = []
    for fr in sel:
        h, w = fr.shape[:2]
        x, y, bw, bh = px(box, w, h)
        crop = fr[y:y + bh, x:x + bw]
        up = 2 if bw < 500 else 1
        if up > 1:
            crop = cv2.resize(crop, None, fx=up, fy=up)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        for d in _hog(rgb, 1):
            cx = (d.left() + d.width() / 2) / up / bw
            cy = (d.top() + d.height() / 2) / up / bh
            out.append((cx, cy, d.width() / up / bw))
    return out


def face_groups(faces):
    """Cluster face hits by x. Returns [(cx, cy, size, hits)] biggest first."""
    groups = []
    for f in sorted(faces):
        if groups and abs(f[0] - groups[-1][-1][0]) < 0.12:
            groups[-1].append(f)
        else:
            groups.append([f])
    res = [(float(np.median([f[0] for f in g])), float(np.median([f[1] for f in g])),
            float(np.median([f[2] for f in g])), len(g)) for g in groups]
    return sorted(res, key=lambda r: -r[3])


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

    # scene must hold 6s+ to count (stops Ableton/cam flicker from popups, plugin windows, view changes)
    def runs():
        out, start = [], 0
        for i in range(1, len(wins) + 1):
            if i == len(wins) or wins[i]["scene"] != wins[start]["scene"]:
                out.append((start, i))
                start = i
        return out
    changed = True
    while changed and len(runs()) > 1:
        changed = False
        rs = runs()
        shortest = min(rs, key=lambda r: r[1] - r[0])
        if shortest[1] - shortest[0] < 3:
            i0, i1 = shortest
            k = rs.index(shortest)
            if k > 0 and (k == len(rs) - 1 or rs[k - 1][1] - rs[k - 1][0] >= rs[k + 1][1] - rs[k + 1][0]):
                fill = wins[i0 - 1]["scene"]
            else:
                fill = wins[i1]["scene"]
            for w in wins[i0:i1]:
                w["scene"] = fill
            changed = True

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

    final = shots

    # turn each shot into concrete crops
    out = []
    for s in final:
        scene, talk, chat = s["key"]
        sc = prof["scenes"][scene]
        cam_box = px(sc["cam"], sw, sh)
        sx = subject_x(cam_maps[scene], s["a"], s["b"], sc.get("subject_x", 0.5))
        panels, chat_rect, cap_y, label = [], None, 1250, scene
        groups = face_groups(faces_in(frames, sc["cam"], s["a"], s["b"]))
        if scene == "framed":
            groups = [g for g in groups if g[2] > 0.08]   # room cam: faces too small to trust, motion works better
        if groups:
            sx, sy = groups[0][0], groups[0][1]
        else:
            sy = sc.get("subject_y", 0.5)
        if scene == "ableton":
            chat_h = 300 if chat else 0
            daw_box = px(sc["daw"], sw, sh)
            full_h = even(OW * daw_box[3] / daw_box[2])        # whole Ableton, full width
            st = heat_stats(daw_maps, s["a"], s["b"])
            zoom_ok = False
            if st and not talk and st["mass"] > 400:
                spread_w, spread_h = st["x1"] - st["x0"], st["y1"] - st["y0"]
                zoom_ok = spread_w < 0.32 and spread_h < 0.45   # action is in one spot -> worth zooming
            shot_len = s["b"] - s["a"]
            idle = ("column" in sc and shot_len >= 6
                    and (st is None or st["mass"] / shot_len < 40))
            if idle:
                # Ableton isn't doing anything: show the stream's left column (chat, word game, cam) instead
                col = px(sc["column"], sw, sh)
                col_h = min(OH, even(OW * col[3] / col[2]))
                top = (OH - col_h) // 2
                panels.append(dict(crop=crop_for(col, OW / col_h, 0.5, 0.5), y=top, h=col_h))
                out.append(dict(a=s["a"], b=s["b"], panels=panels, chat_rect=None, cap_y=int(OH * 0.52),
                                label="COLUMN (chat+game+cam)", overlay=False))
                continue
            if zoom_ok:
                cam_h = 420 if chat else 470
                daw_h = OH - cam_h - chat_h
                daw_crop = crop_for(daw_box, OW / daw_h, st["cx"], st["cy"], 1.0)
                # tighten until the window is ~2x the action area, never past 1.8x
                for z in (1.8, 1.5, 1.25):
                    c = crop_for(daw_box, OW / daw_h, st["cx"], st["cy"], z)
                    if c[0] / daw_box[2] >= (st["x1"] - st["x0"]) * 2 and c[1] / daw_box[3] >= (st["y1"] - st["y0"]) * 2:
                        daw_crop = c
                        break
                label = "DAW zoom"
            else:
                daw_h = full_h
                cam_h = OH - daw_h - chat_h
                daw_crop = crop_for(daw_box, OW / daw_h)
                label = "CAM+DAW"
            panels.append(dict(crop=crop_for(cam_box, OW / cam_h, sx, sy), y=0, h=cam_h))
            panels.append(dict(crop=daw_crop, y=cam_h + chat_h, h=daw_h))
            if chat:
                chat_rect = (cam_h, chat_h)
                label += " +CHAT"
            cap_y = cam_h + chat_h if chat else cam_h
        else:
            people = [g for g in groups if g[3] >= 2] if scene == "fullcam" else []
            if len(people) >= 2:
                # more than one person: never zoom on one of them - frame everybody
                xs = [g[0] for g in people]
                span = (max(xs) - min(xs)) + 0.3            # faces + room for shoulders
                bw_, bh_ = cam_box[2], cam_box[3]
                aspect = min(bw_ / bh_, max(9 / 16, span * bw_ / bh_))
                c = crop_for(cam_box, aspect, (max(xs) + min(xs)) / 2, 0.5)
                ph = min(OH, even(OW / aspect))
                panels.append(dict(crop=c, y=(OH - ph) // 2, h=ph))
                cap_y = min(OH - 220, (OH + ph) // 2 + 90) if ph < OH else 1480
                label = "GROUP" if ph < OH else "CAM (both in frame)"
            else:
                panels.append(dict(crop=crop_for(cam_box, OW / OH, sx, 0.5), y=0, h=OH))
                cap_y = 1480
                label = "CAM" if scene == "fullcam" else "ROOM/GUEST CAM"
            if chat:
                chat_rect = (1380 if label != "GROUP" else 1560, 300)
                cap_y = 1300 if label != "GROUP" else cap_y
                label += " +CHAT"
        out.append(dict(a=s["a"], b=s["b"], panels=panels, chat_rect=chat_rect, cap_y=cap_y,
                        label=label, overlay=scene != "ableton"))
    merged_out = []
    for o in out:
        if merged_out and merged_out[-1]["label"] == o["label"] and merged_out[-1]["panels"] == o["panels"]:
            merged_out[-1]["b"] = o["b"]
        else:
            merged_out.append(o)
    return merged_out, (sw, sh)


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
