"""Record the viewer to an MP4 that plays at the simulation's speed."""

from PIL import Image, ImageOps

# 1080p, the usual presentation size.
VIDEO_SIZE = (1920, 1080)
VIDEO_FPS = 30


class VideoRecorder:
    def __init__(self, path, sim):
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.sim = sim
        # Frames follow simulated time, so a slow machine takes longer to record but the video stays smooth.
        self.stepsPerFrame = max(1, round(1 / (VIDEO_FPS * sim.get_physics_dt())))
        self.step = 0
        self.frames = 0
        self.av = av
        self.container = av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"})
        # H.264 in yuv420p plays in PowerPoint, browsers, and phones.
        self.stream = self.container.add_stream("libx264", rate=VIDEO_FPS, options={"crf": "18", "preset": "veryfast"})
        self.stream.width, self.stream.height = VIDEO_SIZE
        self.stream.pix_fmt = "yuv420p"

    def update(self):
        """Call once per physics step."""
        due = self.step % self.stepsPerFrame == 0
        self.step += 1
        if not due or not self.sim.is_running():
            return
        try:
            image = Image.fromarray(self.sim.visualizers[0].render_rgb_array())
        except Exception:
            # Rendering handles window events, so the window may have just been closed.
            if self.sim.is_running():
                raise
            return
        if image.size != VIDEO_SIZE:
            # The window was resized, or is showing the rover's camera.
            image = ImageOps.pad(image, VIDEO_SIZE)
        self.container.mux(self.stream.encode(self.av.VideoFrame.from_image(image)))
        self.frames += 1

    def close(self):
        self.container.mux(self.stream.encode())
        self.container.close()
        print(f"Saved a {self.frames / VIDEO_FPS:.1f} s recording to {self.path.resolve()}", flush=True)
