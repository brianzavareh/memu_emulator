"""Real game video of a try (for the Coach page player): the newest grabbed frame, written at a steady frame rate to an
H.264 mp4 by ffmpeg (browsers play it). Frame i is at video time i / fps; the caller stores which battle time that is."""
import os, shutil, subprocess, threading, time
import cv2

FPS, SIZE = 30, (400, 640)  # half of MEmu's 800x1280: ~4 MB a minute


class DeviceRecorder:
    """Android's own screenrecord: the game display itself at 800x1280, up to 60 fps, H.264 (sharp, no window capture).
    Read-only, nothing is tapped. Its first frame time isn't known exactly: sync with first_after() on the file."""
    REMOTE = "/sdcard/coach_rec.mp4"

    def __init__(self, adb, serial, path, bitrate=12_000_000):  # 4 Mbit/s smeared fast battle motion at 60 fps
        self.adb, self.serial, self.path, self.bitrate = adb, serial, path, bitrate; self.proc = None; self.start = None

    def _sh(self, cmd, **kw):
        return subprocess.run([self.adb, "-s", self.serial, "shell", cmd], stdin=subprocess.DEVNULL, capture_output=True, **kw)

    def begin(self):
        try:
            if b"screenrecord" not in self._sh("which screenrecord", timeout=5).stdout: return self
            self._sh(f"pkill -INT screenrecord; rm -f {self.REMOTE}", timeout=5)
            self.proc = subprocess.Popen([self.adb, "-s", self.serial, "shell", f"screenrecord --bit-rate {self.bitrate} --time-limit 180 {self.REMOTE}"],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.start = time.perf_counter(); time.sleep(0.4)  # the encoder takes a moment to start
        except Exception as e: print("recorder: screenrecord failed:", e); self.proc = None
        return self

    def end(self):
        """Stop (SIGINT finishes the mp4), copy it next to the run. True if there is a video."""
        if not self.proc: return False
        try:
            self._sh("pkill -INT screenrecord", timeout=5); self.proc.wait(10)
            subprocess.run([self.adb, "-s", self.serial, "pull", self.REMOTE, self.path], stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
            self._sh(f"rm -f {self.REMOTE}", timeout=5)
        except Exception as e: print("recorder: could not finish the video:", e)
        return os.path.isfile(self.path) and os.path.getsize(self.path) > 1000


ADB, SERIAL = r"C:\Program Files\Microvirt\MEmu\adb.exe", "127.0.0.1:21503"


def stop_device(adb=ADB, serial=SERIAL):
    """A try that was killed leaves screenrecord running on the device: stop it (the file stays on /sdcard)."""
    try: subprocess.run([adb, "-s", serial, "shell", "pkill -INT screenrecord"], stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
    except Exception: pass


def first_after(path, is_card, limit=20.0):
    """Video time (s) of the first frame after the intro card ends (the battle start the bot also measures), or None."""
    v = cv2.VideoCapture(path); seen = False
    while True:
        ok, f = v.read()
        if not ok: return None
        t = v.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > limit: return None
        c = is_card(f); seen |= c
        if seen and not c: return t


class Recorder:
    def __init__(self, path, latest, fps=FPS, size=SIZE):
        """latest: a one-item list the caller keeps updated with its newest BGR frame."""
        self.path, self.latest, self.fps, self.size = path, latest, fps, size
        self.proc = None; self.start = None; self.frames = 0; self._stop = threading.Event()

    def begin(self):
        try: import imageio_ffmpeg; ff = imageio_ffmpeg.get_ffmpeg_exe()  # pip package with its own ffmpeg (requirements.txt)
        except Exception: ff = shutil.which("ffmpeg")
        if not ff: print("recorder: ffmpeg not found (pip install imageio-ffmpeg), no game video"); return self
        self.proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.size[0]}x{self.size[1]}",
                                      "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                                      "-movflags", "+faststart", self.path], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.start = time.perf_counter(); threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        frame = None
        while not self._stop.is_set():
            due = self.start + self.frames / self.fps
            wait = due - time.perf_counter()
            if wait > 0: time.sleep(min(0.005, wait)); continue
            if self.latest[0] is not None and (frame is None or self.latest[0] is not self._src):
                self._src = self.latest[0]; frame = cv2.resize(self._src, self.size).tobytes()
            if frame is None: frame = bytes(self.size[0] * self.size[1] * 3)  # nothing grabbed yet: black
            try: self.proc.stdin.write(frame)
            except OSError: return
            self.frames += 1  # behind schedule: the same frame again, so video time stays real time

    _src = None

    def end(self, timeout=20):
        """Stop and finish the file. Returns the number of frames written."""
        if not self.proc: return 0
        self._stop.set(); time.sleep(0.05)
        try: self.proc.stdin.close(); self.proc.wait(timeout)
        except Exception: self.proc.kill()
        return self.frames
