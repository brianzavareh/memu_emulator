"""Real game video of a try (for the Coach page player): the newest grabbed frame, written at a steady frame rate to an
H.264 mp4 by ffmpeg (browsers play it). Frame i is at video time i / fps; the caller stores which battle time that is."""
import shutil, subprocess, threading, time
import cv2

FPS, SIZE = 30, (400, 640)  # half of MEmu's 800x1280: ~4 MB a minute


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
