import tkinter as tk
import sounddevice as sd
import numpy as np
import threading

# ----------------------
# Config
# ----------------------
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
BANDS = 32
WIDTH = 600
HEIGHT = 300

fft_data = np.zeros(BANDS)
lock = threading.Lock()

# ----------------------
# Audio callback
# ----------------------
def audio_callback(indata, frames, time, status):
    global fft_data
    if status:
        return

    samples = indata[:, 0]
    fft = np.abs(np.fft.rfft(samples))
    fft = fft[:BANDS * 4]
    bands = fft.reshape(BANDS, -1).mean(axis=1)
    bands = bands / (np.max(bands) + 1e-6)

    with lock:
        fft_data = bands

# ----------------------
# Tkinter Visualizer
# ----------------------
class Visualizer:
    def __init__(self, root):
        self.root = root
        self.canvas = tk.Canvas(
            root,
            width=WIDTH,
            height=HEIGHT,
            bg="#1a1a1a",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.bars = []
        bar_width = WIDTH / BANDS

        for i in range(BANDS):
            x0 = i * bar_width + 2
            x1 = (i + 1) * bar_width - 2
            bar = self.canvas.create_rectangle(
                x0, HEIGHT, x1, HEIGHT,
                fill="#4dd0e1",
                width=0,
            )
            self.bars.append(bar)

        self.update()

    def update(self):
        with lock:
            data = fft_data.copy()

        for i, value in enumerate(data):
            bar_height = value * HEIGHT
            self.canvas.coords(
                self.bars[i],
                i * WIDTH / BANDS + 2,
                HEIGHT - bar_height,
                (i + 1) * WIDTH / BANDS - 2,
                HEIGHT
            )

        self.root.after(16, self.update)  # ~60 FPS

# ----------------------
# Main
# ----------------------
stream = sd.InputStream(
    channels=1,
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    callback=audio_callback,
)
stream.start()

root = tk.Tk()
root.title("Tkinter Audio Visualizer")
root.geometry(f"{WIDTH}x{HEIGHT}")

Visualizer(root)
root.mainloop()
