"""YouTube guides for any game: search (yt-dlp, no API key), download, and read frames.

YouTube sometimes asks yt-dlp to sign in ("confirm you're not a bot"). Then set
YT_COOKIES_BROWSER=chrome (or edge/firefox) to use your own browser's YouTube login, or
YT_COOKIES=path/to/cookies.txt.
"""
import os
import re
import subprocess
import sys
from typing import Callable, Dict, Iterable, List, Optional

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VIDEOS = os.path.abspath(os.path.join(ROOT, "..", "videos"))  # downloads stay out of git


def ytdlp(*args) -> str:
    extra = []
    if os.environ.get("YT_COOKIES_BROWSER"):
        extra = ["--cookies-from-browser", os.environ["YT_COOKIES_BROWSER"]]
    elif os.environ.get("YT_COOKIES"):
        extra = ["--cookies", os.environ["YT_COOKIES"]]
    return subprocess.run([sys.executable, "-m", "yt_dlp", *extra, *args],
                          capture_output=True, text=True, errors="replace").stdout


def search(queries: Iterable[str], keep: Callable[[str], bool], n: int = 30) -> List[Dict]:
    """Videos from YouTube searches (plain text queries or result/channel URLs) whose title
    passes `keep`, most viewed first: [{id, views, duration, title}]."""
    seen, out = set(), []
    for q in queries:
        url = q if q.startswith("http") else f"ytsearch{n}:{q}"
        for line in ytdlp("--flat-playlist", "--playlist-end", str(n), "--print",
                          "%(id)s|%(view_count)s|%(duration)s|%(title)s", url).splitlines():
            vid, views, dur, title = (line.split("|", 3) + ["", "", ""])[:4]
            if not vid or vid in seen or not keep(title):
                continue
            seen.add(vid)
            out.append({"id": vid, "views": int(views) if views.isdigit() else 0,
                        "duration": float(dur) if re.fullmatch(r"[\d.]+", dur or "") else 0.0,
                        "title": title})
    return sorted(out, key=lambda g: -g["views"])


def download(vid: str, path: str, fmt: str = "bv*[ext=mp4]/b") -> Optional[str]:
    """Save the video to `path` (kept: a second call does nothing). None when YouTube refused."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        info = ytdlp("-f", fmt, "-o", path, "--print", "after_move:%(upload_date)s",
                     f"https://www.youtube.com/watch?v={vid}")
        if not os.path.exists(path):
            return None
        open(os.path.join(os.path.dirname(path), "upload_date.txt"), "w").write(info.strip())
    return path


def open_video(video):
    """GPU video decoding (D3D11/DXVA on Windows) where the driver offers it, CPU otherwise."""
    v = cv2.VideoCapture(video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
    return v if v.isOpened() else cv2.VideoCapture(video)


def game_crop(video):
    """(x0, x1) of the phone picture inside a pillarboxed/landscape recording, as fractions of the width."""
    v = open_video(video); n = int(v.get(7)); cols = []
    for k in np.linspace(0.2, 0.8, 7):
        v.set(1, int(n * k)); ok, f = v.read()
        if ok: cols.append((f.max(2) > 30).mean(0))
    c = np.median(cols, 0) > 0.3; xs = np.flatnonzero(c)
    return (xs[0] / len(c), (xs[-1] + 1) / len(c)) if len(xs) else (0.0, 1.0)


def frames_at(video, times):
    """{t: frame} for video times t, in one forward pass: a seek (set) costs ~0.5 s per call on these files."""
    v = open_video(video); fps = v.get(5) or 30; want = sorted(set(round(t * fps) for t in times if t >= 0)); got, i = {}, -1
    for k in want:
        while i < k:
            if not v.grab(): return {t: got.get(round(t * fps)) for t in times}
            i += 1
        ok, f = v.retrieve(); got[k] = f if ok else None
    return {t: got.get(round(t * fps)) for t in times}


def frames(video, step=0.1, crop=None):
    """(t, BGR frame) every `step` seconds; crop = (x0, x1) fractions of the width."""
    v = open_video(video); fps = v.get(5); i, nxt = -1, 0.0
    while True:
        if not v.grab(): return
        i += 1; t = i / fps
        if t + 1e-6 < nxt: continue  # skipped frames are only grabbed, not converted
        ok, f = v.retrieve(); nxt += step
        if not ok: return
        if crop: W = f.shape[1]; f = f[:, int(crop[0] * W):int(crop[1] * W)]
        yield t, f
