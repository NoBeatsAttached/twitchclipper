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


def trim_black(frames, box):
    """Shrink a box (fractions) past any dark border strips at its edges, judged on a few frames."""
    if not frames:
        return box
    sel = [f for _, f in frames[:: max(1, len(frames) // 5)]][:5]
    h, w = sel[0].shape[:2]
    x, y, bw, bh = px(box, w, h)
    g = np.median(np.stack([cv2.cvtColor(f[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY) for f in sel]), 0)
    cols, rows = g.mean(0), g.mean(1)
    dark = 22
    l, r, t, b = 0, bw, 0, bh
    while l < bw * 0.15 and cols[l] < dark:
        l += 1
    while r > bw * 0.85 and cols[r - 1] < dark:
        r -= 1
    while t < bh * 0.15 and rows[t] < dark:
        t += 1
    while b > bh * 0.85 and rows[b - 1] < dark:
        b -= 1
    # thin border lines (light or dark) hugging the edge: anything in the outer 10px that
    # looks nothing like the picture just inside it gets cut too
    ref = 12
    def off(v, inner):
        return abs(float(v) - float(inner)) > 18
    k = 0
    while k < 10 and r - k - 1 > ref and off(cols[r - k - 1], cols[r - ref]):
        k += 1
    r -= k
    k = 0
    while k < 10 and l + k + ref < bw and off(cols[l + k], cols[l + ref]):
        k += 1
    l += k
    k = 0
    while k < 10 and b - k - 1 > ref and off(rows[b - k - 1], rows[b - ref]):
        k += 1
    b -= k
    k = 0
    while k < 10 and t + k + ref < bh and off(rows[t + k], rows[t + ref]):
        k += 1
    t += k
    if (l, r, t, b) == (0, bw, 0, bh):
        # still step inside by a hair - stream borders are often 1px lines too faint to measure
        l, r, t, b = 2, bw - 2, 2, bh - 2
        return [(x + l) / w, (y + t) / h, (r - l) / w, (b - t) / h]
    pad = 2  # step a couple px inside the edge so no dark line survives scaling
    l = min(l + pad, bw - 2) if l else 0
    r = max(r - pad, l + 2) if r < bw else bw
    t = min(t + pad, bh - 2) if t else 0
    b = max(b - pad, t + 2) if b < bh else bh
    return [(x + l) / w, (y + t) / h, (r - l) / w, (b - t) / h]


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
        # hard colour edge where the stream's left column meets the content area
        # (holds whatever is on screen: Ableton, coloured clips, a browser, a movie)
        f = fr.astype(np.float32)
        rows = slice(int(.1 * h), int(.95 * h))
        sx = sc["daw"][0]
        left = f[rows, int((sx - .016) * w):int((sx - .008) * w)].mean(1)
        right = f[rows, int((sx + .004) * w):int((sx + .012) * w)].mean(1)
        seam = float((np.linalg.norm(left - right, axis=1) > 30).mean())
        if gray > 0.6 or seam > 0.7:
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


def ui_score(fr, box):
    """How 'app-like' a region is: share of rows/columns that are long straight edges."""
    h, w = fr.shape[:2]
    x, y, bw, bh = px(box, w, h)
    g = cv2.cvtColor(fr[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(np.diff(g, axis=0)) > 12
    gx = np.abs(np.diff(g, axis=1)) > 12
    return float((gy.mean(1) > 0.45).mean() + (gx.mean(0) > 0.45).mean())


def raw_motion(frames, box, thr=18):
    """Plain changed-pixel masks (no filtering) - used to spot a movie playing."""
    h, w = frames[0][1].shape[:2]
    x, y, bw, bh = px(box, w, h)
    out, prev = [], None
    for t, fr in frames:
        g = cv2.cvtColor(fr[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY)
        m = np.zeros(g.shape, np.float32) if prev is None else (cv2.absdiff(g, prev) > thr).astype(np.float32)
        if m.mean() > 0.85:     # hard cut / scene switch
            m[:] = 0
        prev = g
        out.append((t, m))
    return out


def interest_window(frames, motion, box, a, b, aspect):
    """Where the good stuff is on screen: coloured clips, waveforms, text, and anything moving.
    Returns (cx, cy, zoom) for crop_for(). Zooms only if the interesting part is clearly in one area."""
    sel = [(t, f) for t, f in frames if a <= t < b] or frames[:1]
    h, w = sel[0][1].shape[:2]
    x, y, bw, bh = px(box, w, h)
    acc = np.zeros((bh, bw), np.float32)
    for _, fr in sel[:: max(1, len(sel) // 6)]:
        hsv = cv2.cvtColor(fr[y:y + bh, x:x + bw], cv2.COLOR_BGR2HSV)
        sat = ((hsv[..., 1] > 90) & (hsv[..., 2] > 70)).astype(np.float32)      # coloured clips / notes
        bright = (hsv[..., 2] > 175).astype(np.float32) * 0.5                    # text, waveforms
        acc += sat + bright
    for t, m in motion:
        if a <= t < b and m.shape == acc.shape:
            acc += m * 3
    acc = cv2.GaussianBlur(acc, (0, 0), 6)
    total = float(acc.sum())
    if total < 1:
        return 0.5, 0.5, 1.0
    ii = cv2.integral(acc)
    best = (0.5, 0.5, 1.0)
    for z in (1.0, 1.35, 1.7):
        if bw / bh > aspect:
            wh, ww = bh / z, bh * aspect / z
        else:
            ww, wh = bw / z, bw / aspect / z
        ww, wh = int(ww), int(wh)
        stepx, stepy = max(1, (bw - ww) // 24), max(1, (bh - wh) // 24)
        top_score, pos = -1, (0, 0)
        for yy in range(0, bh - wh + 1, stepy):
            for xx in range(0, bw - ww + 1, stepx):
                sc_ = ii[yy + wh, xx + ww] - ii[yy, xx + ww] - ii[yy + wh, xx] + ii[yy, xx]
                if sc_ > top_score:
                    top_score, pos = sc_, (xx, yy)
        frac = top_score / total
        cx, cy = (pos[0] + ww / 2) / bw, (pos[1] + wh / 2) / bh
        if z == 1.0 or frac >= 0.7:
            best = (cx, cy, z)
    return best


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
    daw_raw = raw_motion(frames, sc_ab["daw"]) if sc_ab else []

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

    # content mode per window: "video" (a movie / footage playing in the content area) vs "screen" (Ableton, browser)
    for w in wins:
        w["mode"] = "screen"
        if w["scene"] == "ableton":
            fr_maps = [m for t, m in daw_raw if w["a"] <= t < w["b"]]
            mot = float(np.mean([m.mean() for m in fr_maps])) if fr_maps else 0.0
            sel = [f for t, f in frames if w["a"] <= t < w["b"]]
            lines = ui_score(sel[len(sel) // 2], sc_ab["daw"]) if sel else 1.0
            # movies have no straight UI lines and keep moving; Ableton/browsers are full of lines
            if (lines < 0.02 and mot > 0.03) or mot > 0.15:
                w["mode"] = "video"
    # mode must hold 2 windows to flip
    state = wins[0]["mode"]
    for i, w in enumerate(wins):
        if w["mode"] != state and (i + 1 >= len(wins) or wins[i + 1]["mode"] == w["mode"]):
            state = w["mode"]
        w["mode"] = state

    shots = []
    for w in wins:
        k = (w["scene"], w["mode"])
        if shots and shots[-1]["key"] == k:
            shots[-1]["b"] = w["b"]
        else:
            shots.append(dict(key=k, a=w["a"], b=w["b"]))
    merged = []
    for s in shots:
        if merged and s["b"] - s["a"] < MIN_SHOT and s["key"][0] == merged[-1]["key"][0]:
            merged[-1]["b"] = s["b"]
        else:
            merged.append(s)

    # ---- templates (copied from the editor's cuts) -------------------------------------
    #  main scene:   TICKER (127) / CAM full width (~608) / CONTENT zoomed on what matters
    #                if the content is a movie: TICKER / CAM / MOVIE fit to width / STREAM CHAT strip
    #                if 2+ people on cam: TICKER / CONTENT / CAM (bigger, at the bottom)
    #  cam scenes:   9:16 on the person (group = everyone in frame), ticker on top
    out = []
    for s in merged:
        scene, mode = s["key"]
        sc = dict(prof["scenes"][scene])
        shot_frames = [(t, f) for t, f in frames if s["a"] <= t < s["b"]] or frames
        sc["cam"] = trim_black(shot_frames, sc["cam"])
        if "daw" in sc:
            sc["daw"] = trim_black(shot_frames, sc["daw"])
        cam_box = px(sc["cam"], sw, sh)
        panels, cap_y = [], 1250
        groups = face_groups(faces_in(frames, sc["cam"], s["a"], s["b"]))
        if scene == "framed":
            groups = [g for g in groups if g[2] > 0.08]
        sx = groups[0][0] if groups else subject_x(cam_maps[scene], s["a"], s["b"], sc.get("subject_x", 0.5))
        tick = prof.get("ticker")
        top = 0
        if tick:
            tb = px(tick, sw, sh)
            th = even(OW * tb[3] / tb[2])
            panels.append(dict(crop=crop_for(tb, OW / th, 0, 0.5), y=0, h=th))
            top = th
        if scene == "ableton":
            people = [g for g in groups if g[3] >= 2]
            content = px(sc["daw"], sw, sh)
            if mode == "video":
                cam_h = even(OW * cam_box[3] / cam_box[2])
                vid_h = even(OW * content[3] / content[2])
                panels.append(dict(crop=crop_for(cam_box, OW / cam_h), y=top, h=cam_h))
                panels.append(dict(crop=crop_for(content, OW / vid_h), y=top + cam_h, h=vid_h))
                rest = OH - (top + cam_h + vid_h)
                if sc.get("chat") and rest > 160:
                    cb = px(sc["chat"], sw, sh)
                    ch = min(rest, even(OW * cb[3] / cb[2]))
                    panels.append(dict(crop=crop_for(cb, OW / ch, 0, 0), y=OH - ch, h=ch))
                cap_y = top + cam_h
                label = "CAM / MOVIE / CHAT"
            else:
                cam_h = 740 if len(people) >= 2 else even(OW * cam_box[3] / cam_box[2])
                con_h = OH - top - cam_h
                cx, cy, z = interest_window(frames, daw_raw, sc["daw"], s["a"], s["b"], OW / con_h)
                con_crop = crop_for(content, OW / con_h, cx, cy, z)
                cam_crop = crop_for(cam_box, OW / cam_h, (sum(g[0] for g in people) / len(people)) if len(people) >= 2 else 0.5, 0.5)
                if len(people) >= 2:
                    panels.append(dict(crop=con_crop, y=top, h=con_h))
                    panels.append(dict(crop=cam_crop, y=top + con_h, h=cam_h))
                    cap_y = top + con_h
                    label = "SCREEN / GROUP CAM" + (f" zoom {z:.1f}x" if z > 1 else "")
                else:
                    panels.append(dict(crop=cam_crop, y=top, h=cam_h))
                    panels.append(dict(crop=con_crop, y=top + cam_h, h=con_h))
                    cap_y = top + cam_h
                    label = "CAM / SCREEN" + (f" zoom {z:.1f}x" if z > 1 else "")
        else:
            people = []
            if scene == "fullcam":
                # full cam: never crop - show the whole room, fit to width, for context
                ph = even(OW * cam_box[3] / cam_box[2])
                y0 = top + max(0, (OH - top - ph) // 2 - 120)
                panels.append(dict(crop=crop_for(cam_box, OW / ph), y=y0, h=ph))
                out.append(dict(a=s["a"], b=s["b"], panels=panels, chat_rect=None,
                                cap_y=min(OH - 200, y0 + ph + 110), label="FULL CAM", overlay=False))
                continue
            if len(people) >= 2:
                xs = [g[0] for g in people]
                span = (max(xs) - min(xs)) + 0.3
                aspect = min(cam_box[2] / cam_box[3], max(9 / 16, span * cam_box[2] / cam_box[3]))
                c = crop_for(cam_box, aspect, (max(xs) + min(xs)) / 2, 0.5)
                ph = min(OH - top, even(OW / aspect))
                panels.append(dict(crop=c, y=top + (OH - top - ph) // 2, h=ph))
                label = "GROUP"
            else:
                panels.append(dict(crop=crop_for(cam_box, OW / (OH - top), sx, 0.5), y=top, h=OH - top))
                label = "CAM" if scene == "fullcam" else "ROOM/GUEST CAM"
            cap_y = 1480
        out.append(dict(a=s["a"], b=s["b"], panels=panels, chat_rect=None, cap_y=cap_y,
                        label=label, overlay=False))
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
