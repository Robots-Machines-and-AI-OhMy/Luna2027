from contextlib import ExitStack


VIDEO_SIZE = (1920, 1080)
VIDEO_FPS = 30


class VideoRecorder:
    def __init__(self, path):
        self.path = path
        self.files = ExitStack()
        self.container = None
        self.frames = 0

    def capture(self, sim):
        # Four physics steps at 120 Hz give one video frame at 30 fps.
        if sim.get_physics_step_count() % 4 or not sim.visualizers:
            return
        viewer = sim.visualizers[0]
        if viewer.is_closed or not viewer.is_running():
            return

        import av

        if self.container is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            output = self.files.enter_context(self.path.open("xb"))
            self.container = self.files.enter_context(av.open(output, mode="w", format="mp4"))
            self.stream = self.container.add_stream("libx264", rate=VIDEO_FPS)
            self.stream.width, self.stream.height = VIDEO_SIZE
            self.stream.pix_fmt = "yuv420p"

        image = viewer.render_rgb_array()
        frame = av.VideoFrame.from_ndarray(image.copy(), format="rgb24")
        frame = frame.reformat(width=VIDEO_SIZE[0], height=VIDEO_SIZE[1], format="yuv420p")
        frame.pts = self.frames
        self.container.mux(self.stream.encode(frame))
        self.frames += 1

    def close(self):
        try:
            if self.frames:
                self.container.mux(self.stream.encode())
        finally:
            self.files.close()
        if self.frames:
            print(f"Saved recording to {self.path}", flush=True)
