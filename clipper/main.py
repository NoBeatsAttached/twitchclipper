#!/usr/bin/env python3
"""
twitchclipper - give it a Twitch VOD, get vertical clips back.

Pipeline:
  1. Download the VOD's audio only (fast, small) + the chat log.
  2. Score every second of the stream: chat speed, hype words, loudness, drops.
  3. Pick the best non-overlapping moments.
  4. Transcribe around each moment, snap the cut to sentence boundaries.
  5. Download only those sections in 1080p, render 1080x1920 with captions.
"""
import argparse
import html
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("CLIP_WORK", ROOT / "work")).resolve()
OUT = Path(os.environ.get("CLIP_OUT", ROOT / "out")).resolve()
FONTS = ROOT / "fonts"

CHAT_DELAY = 6      # chat reacts ~6s after the moment happens
MIN_GAP = 75        # seconds between picked moments
HYPE = re.compile(
    r"(\b(lul|lol+|lmao+|lmfao|kekw|omegalul|pog+|pogchamp|poggers|holy|sheesh|fire|clip+|"
    r"clip it|insane|crazy|wtf|no way|nahh*|hard+|heat|goes+|banger|gas+|w+|hype|yoo+|ayy+|"
    r"omg|bro+|wow)\b|🔥|😂|💀|😭|🤯|‼|!!!|\?\?\?)",
    re.I,
)


def log(*a):
    print("[clipper]", *a, flush=True)


def run(cmd, **kw):
    cmd = [str(c) for c in cmd]
    log("$", " ".join(cmd)[:240])
    kw.setdefault("check", True)
    return subprocess.run(cmd, **kw)


def is_twitch(vid):
    return bool(vid) and str(vid).isdigit()


def platform(vid):
    if is_twitch(vid):
        return "twitch"
    u = str(vid).lower()
    if "kick.com" in u:
        return "kick"
    if "youtube.com" in u or "youtu.be" in u:
        return "youtube"
    return "other"


def vod_url(vid):
    return f"https://www.twitch.tv/videos/{vid}" if is_twitch(vid) else str(vid)


def link_at(vid, t):
    """Link that jumps to time t, where the platform supports it."""
    t = int(t)
    p = platform(vid)
    if p == "twitch":
        return f"{vod_url(vid)}?t={t // 3600}h{t % 3600 // 60}m{t % 60}s"
    if p == "youtube":
        return f"{vod_url(vid)}{'&' if '?' in vod_url(vid) else '?'}t={t}s"
    if p == "kick":
        return f"{vod_url(vid)}{'&' if '?' in vod_url(vid) else '?'}t={t}"
    return vod_url(vid)


def parse_vod_id(s):
    s = (s or "").strip()
    m = re.search(r"twitch\.tv/videos/(\d+)", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"\d{6,}", s):
        return s
    if s.startswith("http"):
        return s          # Kick, YouTube, anything yt-dlp can read
    sys.exit(f"Couldn't read '{s}'. Paste a full VOD link (Twitch, Kick, YouTube...).")


def parse_time(s):
    s = s.strip().lower()
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", s)
    if m and any(m.groups()):
        h, mi, se = (float(x) if x else 0 for x in m.groups())
        return h * 3600 + mi * 60 + se
    t = 0.0
    for p in s.split(":"):
        t = t * 60 + float(p)
    return t


def parse_ranges(s):
    out = []
    for part in re.split(r"[,\n;]+", s or ""):
        part = part.strip()
        if not part:
            continue
        a, b = re.split(r"\s*(?:-|to)\s*", part, maxsplit=1)
        a, b = parse_time(a), parse_time(b)
        if b > a:
            out.append((a, b))
    return out


def hms(t):
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


def twitch_t(t):
    t = int(t)
    return f"{t // 3600}h{t % 3600 // 60}m{t % 60}s"


def probe(path):
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path],
            capture_output=True, text=True)
    d = json.loads(r.stdout)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    return {
        "duration": float(d["format"].get("duration", 0)),
        "w": int(v["width"]) if v else 1920,
        "h": int(v["height"]) if v else 1080,
    }


# ---------------------------------------------------------------- downloads

def tdl_exe():
    exe = os.environ.get("TDL", str(ROOT / "tdl" / "TwitchDownloaderCLI"))
    return exe if Path(exe).exists() else None


def tdl_auth():
    tok = os.environ.get("TWITCH_OAUTH", "").strip()
    if tok.lower().startswith("oauth:"):
        tok = tok[6:]
    return ["--oauth", tok] if tok else []


def get_info(vid):
    try:
        r = run(["yt-dlp", "-J", "--no-warnings"] + ytdlp_auth(vid) + [vod_url(vid)], capture_output=True, text=True)
        return json.loads(r.stdout)
    except subprocess.CalledProcessError as e:
        log("yt-dlp couldn't read the VOD info:\n" + (e.stderr or "")[-1500:])
    except Exception as e:
        log("yt-dlp info failed:", e)
    exe = tdl_exe() if is_twitch(vid) else None
    if exe:
        try:
            r = run([exe, "info", "--id", vid, "--format", "raw"] + tdl_auth(), capture_output=True, text=True)
            d = json.JSONDecoder().raw_decode(r.stdout[r.stdout.index("{"):])[0]
            v = (d.get("data") or {}).get("video") or d
            return {"title": v.get("title") or f"VOD {vid}", "duration": v.get("lengthSeconds") or 0}
        except Exception as e:
            log("TwitchDownloader info failed too:", e)
    return {"title": f"VOD {vid}" if is_twitch(vid) else "VOD", "duration": 0}


def ytdlp_auth(vid=None):
    if vid is not None and not is_twitch(vid):
        return []
    tok = os.environ.get("TWITCH_OAUTH", "").strip()
    if tok.lower().startswith("oauth:"):
        tok = tok[6:]
    if not tok:
        return []
    jar = WORK / "cookies.txt"
    jar.write_text("# Netscape HTTP Cookie File\n"
                   f".twitch.tv\tTRUE\t/\tTRUE\t2147483647\tauth-token\t{tok}\n")
    return ["--cookies", str(jar)]


def ytdlp_or_tdl(ytdlp_args, tdl_args, label, vid=None):
    """Try yt-dlp first; if Twitch blocks it, fall back to TwitchDownloaderCLI."""
    try:
        run(["yt-dlp", "--no-warnings", "--no-part"] + ytdlp_auth(vid) + ytdlp_args, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError as e:
        log(f"yt-dlp failed on {label}:\n" + (e.stderr or "")[-1500:])
    if vid is not None and not is_twitch(vid):
        sys.exit(f"Couldn't download {label} from {platform(vid)}. The yt-dlp error is above. "
                 "If the VOD is private or subscriber-only on that site, it can't be downloaded.")
    exe = tdl_exe()
    if not exe:
        sys.exit(f"Couldn't download {label}: yt-dlp failed and TwitchDownloaderCLI isn't installed.")
    log(f"falling back to TwitchDownloaderCLI for {label}")
    r = run([exe, "videodownload"] + tdl_args + tdl_auth(), capture_output=True, text=True, check=False)
    if r.returncode != 0:
        sys.exit(f"Couldn't download {label}. TwitchDownloaderCLI said:\n{(r.stdout + r.stderr)[-2000:]}\n"
                 "If this VOD is subscriber-only, add a TWITCH_OAUTH secret (see README).")
    return True


def download_audio(vid):
    have = list(WORK.glob("audio.*"))
    if have:
        return have[0]
    ytdlp_or_tdl(["-f", "Audio_Only/bestaudio/ba/worst", "-o", str(WORK / "audio.%(ext)s"), vod_url(vid)],
                 ["--id", str(vid), "-q", "Audio", "-o", str(WORK / "audio.mp4")], "the VOD audio", vid)
    return next(WORK.glob("audio.*"))


def download_chat(vid):
    if not is_twitch(vid):
        log(f"No chat download for {platform(vid)} VODs - picking moments from the audio.")
        return None
    path = WORK / "chat.json"
    if path.exists():
        return path
    exe = tdl_exe()
    if not exe:
        log("Chat downloader not found - scoring on audio only.")
        return None
    try:
        run([exe, "chatdownload", "--id", vid, "-o", path], timeout=3600)
        return path if path.exists() else None
    except Exception as e:
        log("Chat download failed - scoring on audio only:", e)
        return None


def download_section(vid, a, b, idx):
    for f in WORK.glob(f"src_{idx:02d}.*"):
        f.unlink()
    ytdlp_or_tdl(["-f", "1080p60/1080p/1080p30/bv*[height<=1080]+ba/b[height<=1080]/best",
                  "--download-sections", f"*{a:.2f}-{b:.2f}",
                  "-o", str(WORK / f"src_{idx:02d}.%(ext)s"), vod_url(vid)],
                 ["--id", vid, "-q", "1080p60", "-b", f"{int(a)}s", "-e", f"{int(math.ceil(b))}s",
                  "-o", str(WORK / f"src_{idx:02d}.mp4")], f"clip {idx}", vid)
    return next(WORK.glob(f"src_{idx:02d}.*"))


# ---------------------------------------------------------------- signals

def pcm(path, ss=None, dur=None, rate=8000):
    cmd = ["ffmpeg", "-v", "error"]
    if ss is not None:
        cmd += ["-ss", f"{max(0, ss):.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def per_second_db(path, af="anull", sr=8000):
    """Stream the whole VOD audio, return loudness (dB) per second. Works on 24h files."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                          "-af", af, "-f", "s16le", "-"], stdout=subprocess.PIPE)
    out, carry = [], np.zeros(0, np.float32)
    while True:
        b = p.stdout.read(sr * 2 * 120)
        if not b:
            break
        x = np.concatenate([carry, np.frombuffer(b, np.int16).astype(np.float32) / 32768.0])
        n = len(x) // sr
        if n:
            out.append(np.sqrt((x[: n * sr].reshape(n, sr) ** 2).mean(1) + 1e-10))
        carry = x[n * sr:]
    p.wait()
    rms = np.concatenate(out) if out else np.zeros(1)
    return 20 * np.log10(rms + 1e-10)


def smooth(x, w):
    if w <= 1 or len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="same")


def robust_z(x, block=60, span=5):
    """How unusual each second is vs. the surrounding ~10 minutes."""
    n = len(x)
    if n == 0:
        return x
    nb = math.ceil(n / block)
    bm = np.array([np.median(x[i * block:(i + 1) * block]) for i in range(nb)])
    base = np.array([np.median(bm[max(0, i - span):i + span + 1]) for i in range(nb)])
    base_s = np.interp(np.arange(n), np.arange(nb) * block + block / 2, base)
    dev = x - base_s
    mad = np.median(np.abs(dev)) * 1.4826
    if mad < 1e-6:
        mad = np.std(dev) + 1e-6
    return np.clip(dev / mad, -3, 8), base_s


def chat_series(chat_path, n):
    rate, hype, users = np.zeros(n), np.zeros(n), np.zeros(n)
    if not chat_path:
        return None
    data = json.loads(Path(chat_path).read_text(encoding="utf-8"))
    seen = {}
    total = 0
    msgs = []
    for c in data.get("comments", []):
        t = int(c.get("content_offset_seconds", -1))
        if not 0 <= t < n:
            continue
        body = (c.get("message") or {}).get("body", "") or ""
        who = ((c.get("commenter") or {}).get("name") or (c.get("commenter") or {}).get("display_name") or "")
        if body.startswith("!"):
            continue  # bot commands
        total += 1
        msgs.append((float(c.get("content_offset_seconds", 0)), (c.get("commenter") or {}).get("display_name") or who,
                     (c.get("message") or {}).get("user_color") or "", body))
        rate[t] += 1
        hype[t] += len(HYPE.findall(body)) + (1 if len(body) > 6 and body.isupper() else 0)
        if seen.get(who, -999) < t - 30:
            users[t] += 1
            seen[who] = t
    log(f"chat: {total} messages ({total / max(1, n / 60):.1f}/min)")
    return {"rate": rate, "hype": hype, "users": users, "total": total, "msgs": msgs}


def shift_earlier(x, s):
    if s <= 0:
        return x
    y = np.zeros_like(x)
    y[:-s] = x[s:]
    return y


def score_stream(loud, low, chat, lo, hi):
    n = len(loud)
    z_loud, _ = robust_z(smooth(loud, 5))
    # "drop": bass energy jumps vs the 8 seconds before
    low_s = smooth(low, 3)
    prev = np.concatenate([np.full(8, low_s[0]), low_s[:-8]]) if n > 8 else low_s
    z_drop, _ = robust_z(np.maximum(0, low_s - prev))

    parts = {"loud": z_loud, "drop": z_drop}
    per_min = chat["total"] / max(1, n / 60) if chat else 0
    if chat and chat["total"] >= 20:
        cr = shift_earlier(smooth(chat["rate"], 15) * 15, CHAT_DELAY)
        cu = shift_earlier(smooth(chat["users"], 15) * 15, CHAT_DELAY)
        ch = shift_earlier(smooth(chat["hype"], 15) * 15, CHAT_DELAY)
        z_rate, base_rate = robust_z(cr)
        z_users, _ = robust_z(cu)
        z_hype, _ = robust_z(ch)
        parts.update(chat=z_rate, users=z_users, hype=z_hype, _rate=cr, _base=base_rate, _hyperaw=ch)
        if per_min >= 3:
            w = dict(chat=1.0, users=0.6, hype=0.8, loud=0.5, drop=0.4)
        else:  # thin chat: lean on the audio more
            w = dict(chat=0.7, users=0.4, hype=0.6, loud=0.8, drop=0.6)
    else:
        w = dict(loud=1.0, drop=0.8)
    score = sum(w[k] * parts[k] for k in w)
    score = smooth(score, 5)
    mask = np.zeros(n, bool)
    mask[int(lo):int(min(hi, n))] = True
    score = np.where(mask, score, -1e9)
    log("weights:", w)
    return score, parts


def pick_peaks(score, k):
    order = np.argsort(-score)
    picks = []
    for t in order:
        if score[t] <= -1e8 or len(picks) >= k:
            break
        if all(abs(t - p) >= MIN_GAP for p in picks):
            picks.append(int(t))
    return sorted(picks)


def why(t, parts):
    bits = []
    if "_rate" in parts:
        r, b = parts["_rate"][t], max(0.5, parts["_base"][t])
        if r / b >= 1.5:
            bits.append(f"chat {r / b:.1f}x normal")
        if parts["_hyperaw"][t] >= 3:
            bits.append(f"{int(parts['_hyperaw'][t])} hype msgs")
    if parts["loud"][t] > 1.5:
        bits.append("loud")
    if parts["drop"][t] > 2:
        bits.append("bass drop")
    return ", ".join(bits) or "audio/chat bump"


# ---------------------------------------------------------------- transcript + snapping

_model = None


def transcribe(audio, a, b, lang):
    global _model
    from faster_whisper import WhisperModel
    if _model is None:
        name = os.environ.get("WHISPER_MODEL", "small")
        log("loading whisper", name)
        _model = WhisperModel(name, device="cpu", compute_type="int8")
    a = max(0, a)
    # hand whisper raw samples (ffmpeg-decoded) so it never touches PyAV's file reader
    samples = pcm(audio, ss=a, dur=b - a, rate=16000)
    segs, _ = _model.transcribe(samples, language=lang or None, vad_filter=True, word_timestamps=True,
                                beam_size=1, condition_on_previous_text=False)
    sents, words = [], []
    for s in segs:
        if s.no_speech_prob > 0.6 or s.avg_logprob < -1.0:
            continue
        txt = s.text.strip()
        if not txt or re.fullmatch(r"(thank you\.?|thanks for watching!?|you|\.+)", txt, re.I):
            continue
        sents.append((s.start + a, s.end + a, txt))
        for w in s.words or []:
            ww = w.word.strip()
            if ww:
                words.append((w.start + a, w.end + a, ww))
    return sents, words


def quiet_point(loud, t, r=2):
    lo, hi = max(0, int(t - r)), min(len(loud), int(t + r) + 1)
    if hi <= lo:
        return t
    return lo + int(np.argmin(loud[lo:hi])) + 0.5


def snap(a, b, sents, loud, min_len, max_len):
    # start: don't begin mid-sentence; prefer a sentence start near the target
    inside = [s for s in sents if s[0] < a < s[1] and a - s[0] <= 8]
    if inside:
        a = inside[0][0] - 0.2
    else:
        near = [s[0] for s in sents if a - 6 <= s[0] <= a + 4]
        a = (min(near, key=lambda x: abs(x - a)) - 0.2) if near else quiet_point(loud, a)
    # end: finish the sentence if it fits, otherwise end before it
    inside = [s for s in sents if s[0] < b < s[1]]
    if inside:
        s = inside[0]
        if s[1] + 0.3 - a <= max_len:
            b = s[1] + 0.3
        elif s[0] - a >= min_len:
            b = s[0] - 0.1
    else:
        near = [s[1] for s in sents if b - 4 <= s[1] <= b + 6 and s[1] - a <= max_len]
        b = (min(near, key=lambda x: abs(x - b)) + 0.3) if near else quiet_point(loud, b)
    if b - a < min_len:
        b = a + min_len
    if b - a > max_len:
        b = a + max_len
    return max(0, a), b


# ---------------------------------------------------------------- alignment

def align(clip_file, audio, approx_t0, clip_len):
    """Find exactly where the downloaded section starts in the VOD (HLS cuts aren't exact)."""
    try:
        rate, hop = 100, 80
        def env(x):
            n = len(x) // hop
            e = np.log(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-8))
            return (e - e.mean()) / (e.std() + 1e-6)
        c = env(pcm(clip_file, dur=min(clip_len, 60)))
        ss = max(0, approx_t0 - 30)
        m = env(pcm(audio, ss=ss, dur=min(clip_len, 60) + 60))
        if len(m) <= len(c) or len(c) < 300:
            return approx_t0
        corr = np.correlate(m, c, mode="valid") / len(c)
        k = int(np.argmax(corr))
        if corr[k] < 0.3:
            log(f"  align weak ({corr[k]:.2f}), using requested start")
            return approx_t0
        t0 = ss + k / rate
        log(f"  aligned: section starts at {t0:.2f}s (asked {approx_t0:.2f}s, conf {corr[k]:.2f})")
        return t0
    except Exception as e:
        log("  align failed:", e)
        return approx_t0


# ---------------------------------------------------------------- captions + render

def ass_time(t):
    t = max(0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def write_ass(words, a, b, path, y, font, y_at=None, extra=()):
    chunks, cur = [], []
    for w in words:
        if w[1] <= a or w[0] >= b:
            continue
        if cur and (len(cur) >= 3 or w[0] - cur[-1][1] > 0.6
                    or len(" ".join(x[2] for x in cur + [w])) > 18):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    lines = []
    for i, c in enumerate(chunks):
        s = max(c[0][0], a) - a
        e = c[-1][1] - a + 0.25
        if i + 1 < len(chunks):
            e = min(e, chunks[i + 1][0][0] - a)
        e = min(max(e, s + 0.25), b - a)
        text = " ".join(x[2] for x in c).upper()
        text = re.sub(r"[{}\\]", "", re.sub(r"[.,;:]+(?=\s|$)", "", text))
        pos = f"\\an5\\pos(540,{y_at(s)})" if y_at else ""
        lines.append(f"Dialogue: 2,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,"
                     f"{{{pos}\\fscx82\\fscy82\\t(0,90,\\fscx100\\fscy100)}}{text}")
    path.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        f"Style: Cap,{font},96,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,1,0,0,0,100,100,1,0,1,7,2,8,60,60,{y},1\n"
        "Style: Chat,DejaVu Sans,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,7,40,40,0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(list(lines) + list(extra)) + "\n", encoding="utf-8")
    return len(lines)


def even(x):
    return int(round(x / 2)) * 2


def layout_graph(L, w, h):
    """Returns (filtergraph ending in [base], caption_y)."""
    bg = ("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
          "boxblur=20:2,eq=brightness=-0.15")
    kind = L.get("type", "blur")
    if kind == "center":
        return "[0:v]scale=-2:1920,crop=1080:1920,setsar=1[base]", 1350
    if kind == "split":
        def crop(bx):
            x, y, bw, bh = bx
            return (f"crop={even(w * bw)}:{even(h * bh)}:{even(w * x)}:{even(h * y)},scale=1080:-2",
                    even(1080 * (h * bh) / (w * bw)))
        cam_f, cam_h = crop(L["facecam"])
        con_f, con_h = crop(L["content"])
        gap = L.get("gap", 30)
        top = L.get("top", max(120, (1920 - cam_h - con_h - gap - 260) // 2))
        if L.get("facecam_on_top", True):
            first, second, y2 = "cam", "con", top + cam_h + gap
        else:
            first, second, y2 = "con", "cam", top + con_h + gap
        bottom = top + cam_h + con_h + gap
        g = (f"[0:v]split=3[s0][s1][s2];[s0]{bg}[bg];[s1]{cam_f}[cam];[s2]{con_f}[con];"
             f"[bg][{first}]overlay=0:{top}[t1];[t1][{second}]overlay=0:{y2},setsar=1[base]")
        return g, min(1650, bottom + 50)
    # blur (default): whole stream, fit to width, blurred fill
    fg_h = even(1080 * h / w)
    y = L.get("content_y", (1920 - fg_h) // 2 - 140)
    return (f"[0:v]split[s0][s1];[s0]{bg}[bg];[s1]scale=1080:-2[fg];"
            f"[bg][fg]overlay=0:{y},setsar=1[base]"), min(1650, y + fg_h + 60)


def finish(silent, src, t_in, dur, ass_path, out):
    vf = f"ass='{ass_path}':fontsdir='{FONTS}'" if ass_path else "null"
    run(["ffmpeg", "-v", "error", "-y", "-i", silent, "-ss", f"{max(0, t_in):.3f}", "-t", f"{dur:.3f}", "-i", src,
         "-map", "0:v", "-map", "1:a", "-vf", vf, "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out])


def render(src, t_in, dur, L, ass_path, out, meta):
    graph, _ = layout_graph(L, meta["w"], meta["h"])
    if ass_path:
        graph += f";[base]ass='{ass_path}':fontsdir='{FONTS}'[v]"
    else:
        graph += ";[base]null[v]"
    graph += ";[0:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a]"
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, t_in):.3f}", "-i", src, "-t", f"{dur:.3f}",
         "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-r", "30",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out])


# ---------------------------------------------------------------- reports

def write_reports(clips, info, vid):
    title = info.get("title", "VOD")
    tl = [f"{title}", ""]
    for c in clips:
        link = f"  {link_at(vid, c['start'])}" if vid else ""
        tl.append(f"#{c['n']:02d}  {hms(c['start'])} -> {hms(c['end'])}  ({c['length']:.0f}s)  {c['why']}{link}")
        if c["transcript"]:
            tl.append(f"      \"{c['transcript'][:140]}\"")
    (OUT / "timestamps.txt").write_text("\n".join(tl) + "\n", encoding="utf-8")
    (OUT / "clips.json").write_text(json.dumps({"vod": vid, "title": title, "clips": clips}, indent=2))
    rows = []
    for c in clips:
        link = link_at(vid, c["start"]) if vid else ""
        vsrc = c["file"] if (OUT / c["file"]).exists() else f"raw/{c['file']}"
        rows.append(f"<div class=c><video src='{html.escape(vsrc)}' controls preload=metadata></video>"
                    f"<div><b>#{c['n']}</b> · {hms(c['start'])} · {c['length']:.0f}s · score {c['score']:.1f}"
                    f"<br><i>{html.escape(c['why'])}</i>"
                    + (f"<br><a href='{link}'>open on Twitch</a>" if link else "")
                    + f"<p>{html.escape(c['transcript'][:240])}</p></div></div>")
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        f"<title>Clips - {html.escape(title)}</title><style>body{{background:#0b0b0b;color:#eee;font:15px system-ui;"
        "margin:20px}}.c{display:flex;gap:16px;margin:0 0 28px}video{width:220px;border-radius:8px;background:#000}"
        "a{color:#7cc4ff}i{color:#aaa}</style>"
        f"<h2>{html.escape(title)}</h2>" + "".join(rows), encoding="utf-8")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        lines = [f"## 🎬 {len(clips)} clips — {title}", "",
                 "Download them from **Artifacts** at the bottom of this page.", "",
                 "| # | VOD time | Length | Score | Why | Shots | What's said |", "|---|---|---|---|---|---|---|"]
        for c in clips:
            t = f"[{hms(c['start'])}]({link_at(vid, c['start'])})" if vid else hms(c["start"])
            said = c["transcript"][:90].replace("|", "/") or "—"
            lines.append(f"| {c['n']} | {t} | {c['length']:.0f}s | {c['score']:.1f} | {c['why']} | {c.get('cuts') or '—'} | {said} |")
        lines += ["", "Want a different cut? Re-run with **my own timestamps** filled in, e.g. "
                  f"`{hms(clips[0]['start']) if clips else '1:02:30'}-{hms(clips[0]['end']) if clips else '1:03:10'}`"]
        with open(summ, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main

FRIENDLY = {"g-rex": "grex", "other streamer": "auto", "simple - full screen": "blur",
            "simple - center crop": "center"}


def load_layout(name):
    presets = json.loads((ROOT / "presets.json").read_text())
    name = (name or "blur").strip()
    name = FRIENDLY.get(name.lower(), name)
    if name in presets:
        return presets[name]
    if name == "auto":
        return {"type": "director", "scenes": {"framed": presets["grex"]["scenes"]["framed"],
                                               "fullcam": presets["grex"]["scenes"]["fullcam"]}}
    if name in ("blur", "center"):
        return {"type": name}
    log(f"Unknown layout '{name}', using blur. Options: blur, center, {', '.join(presets)}")
    return {"type": "blur"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", help="Twitch VOD link or ID")
    ap.add_argument("--source", help="local video file instead of downloading (testing)")
    ap.add_argument("--chat", help="local chat json (testing)")
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--length", type=float, default=35)
    ap.add_argument("--layout", default="blur")
    ap.add_argument("--output", default="vertical", help="vertical, raw (original 16:9 cut, no edit), or both")
    ap.add_argument("--captions", default="true")
    ap.add_argument("--ranges", default="", help="your own timestamps: 1:02:30-1:03:10, 2:00:00-2:00:40")
    ap.add_argument("--window", default="", help="only search part of the VOD: 0:30:00-3:00:00")
    ap.add_argument("--language", default="en")
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    captions = str(args.captions).lower() in ("1", "true", "yes", "on")
    L = load_layout(args.layout)
    target = max(10, args.length)
    min_len, max_len = max(8, target * 0.6), target * 1.6
    font = "Anton" if (FONTS / "Anton-Regular.ttf").exists() else "DejaVu Sans"

    if args.source:
        vid, audio = None, Path(args.source)
        info = {"title": Path(args.source).stem}
        chat_path = args.chat
    else:
        vid = parse_vod_id(args.vod)
        info = get_info(vid)
        log(f"{platform(vid)} VOD: {info.get('title')} ({hms(info.get('duration') or 0)})")
        audio = download_audio(vid)
        chat_path = args.chat or download_chat(vid)

    log("measuring audio...")
    loud = per_second_db(audio)
    low = per_second_db(audio, "lowpass=f=150")
    n = min(len(loud), len(low))
    loud, low = loud[:n], low[:n]
    log(f"audio length {hms(n)}")

    manual = parse_ranges(args.ranges)
    picks = []
    chat = chat_series(chat_path, n) if chat_path else None
    msgs = chat["msgs"] if chat else []
    if manual:
        for a, b in manual:
            picks.append(dict(a=a, b=b, peak=a, score=0.0, why="your timestamps"))
    else:
        if args.window:
            lo, hi = parse_ranges(args.window)[0]
        else:
            lo, hi = min(120, n * 0.05), n - 20
        score, parts = score_stream(loud, low, chat, lo, hi)
        for p in pick_peaks(score, args.clips):
            a = p - target * 0.62
            picks.append(dict(a=max(0, a), b=a + target, peak=p, score=float(score[p]), why=why(p, parts)))
    log(f"{len(picks)} moments picked")

    clips = []
    for i, pk in enumerate(picks, 1):
        a, b = pk["a"], pk["b"]
        log(f"--- clip {i}: around {hms(pk['peak'])} ({pk['why']})")
        sents, words = [], []
        if captions or not manual:
            try:
                sents, words = transcribe(audio, a - 10, b + 10, args.language)
            except Exception as e:
                log("  transcription failed:", e)
        if not manual:
            a, b = snap(a, b, sents, loud, min_len, max_len)
        dur = b - a
        if args.source:
            src, t0 = Path(args.source), 0.0
        else:
            sec_a = max(0, a - 6)
            src = download_section(vid, sec_a, b + 6, i)
            t0 = align(src, audio, sec_a, dur + 12)
        meta = probe(src)
        name = f"{i:02d}_{twitch_t(a)}.mp4"
        cuts = ""
        want = (args.output or "vertical").lower()
        want = {"edited clips + raw cuts": "both", "edited clips only": "vertical", "raw cuts only": "raw"}.get(want, want)
        if want in ("raw", "both"):
            (OUT / "raw").mkdir(exist_ok=True)
            run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(0, a - t0):.3f}", "-i", src, "-t", f"{dur:.3f}",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "192k",
                 "-movflags", "+faststart", OUT / "raw" / name])
        if want == "raw":
            pass
        elif L.get("type") == "director":
            import director
            words_rel = [(w0 - a, w1 - a, t) for w0, w1, t in words if w1 > a and w0 < b]
            msgs_rel = [(t - a, nm, col, tx) for t, nm, col, tx in msgs if a - 25 <= t <= b]
            shots, _ = director.plan(src, a - t0, dur, L, words_rel, [m[0] for m in msgs_rel if m[0] >= 0])
            cuts = " · ".join(f"{s['a']:.0f}-{s['b']:.0f}s {s['label']}" for s in shots)
            log("  shots:", cuts)
            silent = director.render_shots(src, a - t0, shots, WORK, i, run)
            def y_at(t, shots=shots):
                for s in shots:
                    if s["a"] <= t < s["b"]:
                        return s["cap_y"]
                return shots[-1]["cap_y"] if shots else 1250
            ass = WORK / f"c{i:02d}.ass"
            write_ass(words if captions else [], a, b, ass, 0, font, y_at=y_at,
                      extra=director.chat_events(shots, msgs_rel))
            finish(silent, src, a - t0, dur, ass, OUT / name)
            silent.unlink(missing_ok=True)
        else:
            ass = None
            if captions and words:
                ass = WORK / f"c{i:02d}.ass"
                _, cap_y = layout_graph(L, meta["w"], meta["h"])
                write_ass(words, a, b, ass, cap_y, font)
            render(src, a - t0, dur, L, ass, OUT / name, meta)
        if not args.source:
            src.unlink(missing_ok=True)
        said = " ".join(s[2] for s in sents if s[1] > a and s[0] < b)
        clips.append(dict(n=i, file=name, start=round(a, 2), end=round(b, 2), length=round(dur, 1),
                          score=round(pk["score"], 2), why=pk["why"], transcript=said, cuts=cuts))
        log(f"  -> {name} ({dur:.1f}s)")

    write_reports(clips, info, vid)
    log(f"done: {len(clips)} clips in {OUT}")


if __name__ == "__main__":
    main()
