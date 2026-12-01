import math
import time
from collections import deque
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

import cv2


class PacedVideo:
    def __init__(self, path, stop, paused):
        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.capture.isOpened() or not math.isfinite(self.fps) or self.fps <= 0:
            self.capture.release()
            raise OSError(f"Nie można otworzyć filmu: {path.name}")
        self.stop = stop
        self.paused = paused
        self.index = 0
        self.timestamp_s = 0.0
        self.origin = None

    def read(self):
        if self.origin is None:
            self.origin = time.monotonic()
        timestamp = self.index / self.fps
        while not self.stop.is_set():
            if self.paused.is_set():
                pause_start = time.monotonic()
                while self.paused.is_set() and not self.stop.wait(0.02):
                    pass
                self.origin += time.monotonic() - pause_start
                continue
            remaining = self.origin + timestamp - time.monotonic()
            if remaining <= 0:
                ok, frame = self.capture.read()
                if ok:
                    self.timestamp_s = timestamp
                    self.index += 1
                return ok, frame
            self.stop.wait(min(remaining, 0.02))
        return False, None

    def release(self):
        self.capture.release()


def run_video_app(initial_path, make_detectors, analyze):
    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("Podgląd kogutów")
    root.geometry("1040x660")
    root.minsize(480, 340)

    toolbar = ttk.Frame(root, padding=10)
    toolbar.pack(fill="x")
    status = tk.StringVar(value="Wybierz film MP4")
    ttk.Label(root, textvariable=status, padding=(10, 7)).pack(side="bottom", fill="x")
    ttk.Label(toolbar, text="Różowa ramka: lampa").pack(side="right", padx=6)
    canvas = tk.Canvas(root, background="#111827", highlightthickness=0)
    canvas.pack(fill="both", expand=True)
    image = canvas.create_image(0, 0, anchor="center")

    jobs = Queue()
    messages = Queue()
    frames = Queue(maxsize=1)
    session = 0
    stop = Event()
    paused = Event()
    photo = None
    shown_at = deque()  # czasy wyświetlenia klatek z ostatniej sekundy (do liczenia FPS)

    def offer_frame(entry):
        try:
            frames.put_nowait(entry)
        except Full:
            try:
                frames.get_nowait()
            except Empty:
                pass
            frames.put_nowait(entry)

    def worker():
        detectors = None
        while (job := jobs.get()) is not None:
            token, path, cancelled, pause = job
            if cancelled.is_set():
                continue
            try:
                if detectors is None:
                    detectors = make_detectors()
                if cancelled.is_set():
                    continue
                capture = PacedVideo(path, cancelled, pause)
                count = analyze(
                    capture, detectors, cancelled,
                    lambda frame, record: offer_frame((token, frame, record)),
                )
                if not count and not cancelled.is_set():
                    raise OSError("Film nie dostarczył żadnej klatki.")
                messages.put((token, "Koniec filmu"))
            except Exception as error:
                messages.put((token, f"Błąd: {error}"))

    def start(path):
        nonlocal session, stop, paused
        stop.set()
        session += 1
        stop, paused = Event(), Event()
        shown_at.clear()
        canvas.itemconfigure(image, image="")
        status.set(f"Ładowanie filmu i detektorów…  ·  {path.name}")
        pause_button.configure(text="Wstrzymaj", state="normal")
        jobs.put((session, path, stop, paused))

    def choose():
        filename = filedialog.askopenfilename(
            parent=root, title="Otwórz film", filetypes=(("Filmy MP4", "*.mp4"), ("Wszystkie pliki", "*.*"))
        )
        if filename:
            start(Path(filename))

    def toggle_pause():
        if paused.is_set():
            paused.clear()
            shown_at.clear()
            pause_button.configure(text="Wstrzymaj")
            status.set("Wznawianie…")
        else:
            paused.set()
            pause_button.configure(text="Wznów")
            status.set("Wstrzymano")

    def refresh():
        nonlocal photo
        try:
            token, frame, record = frames.get_nowait()
        except Empty:
            pass
        else:
            if token == session:
                height, width = frame.shape[:2]
                scale = min(canvas.winfo_width() / width, canvas.winfo_height() / height)
                if abs(scale - 1) > 0.01:
                    frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                _, encoded = cv2.imencode(".ppm", frame)
                photo = tk.PhotoImage(data=encoded.tobytes(), format="PPM")
                canvas.coords(image, canvas.winfo_width() // 2, canvas.winfo_height() // 2)
                canvas.itemconfigure(image, image=photo)
                if not paused.is_set():
                    now = time.monotonic()
                    shown_at.append(now)
                    while now - shown_at[0] > 1.0:
                        shown_at.popleft()
                    span = now - shown_at[0]
                    fps = (len(shown_at) - 1) / span if span > 0 else 0.0
                    active = int(record["emergency_active"])
                    status.set(
                        f"FPS {fps:.1f}  ·  "
                        f"Pojazdy {len(record['vehicles'])}  ·  "
                        f"Aktywne koguty {'TAK' if active else 'NIE'}"
                    )
        while not messages.empty():
            token, message = messages.get_nowait()
            if token == session:
                status.set(message)
                pause_button.configure(state="disabled")
        root.after(5, refresh)

    def close():
        stop.set()
        jobs.put(None)
        root.destroy()

    ttk.Button(toolbar, text="Otwórz film", command=choose).pack(side="left")
    pause_button = ttk.Button(toolbar, text="Wstrzymaj", command=toggle_pause, state="disabled")
    pause_button.pack(side="left", padx=(8, 0))
    root.protocol("WM_DELETE_WINDOW", close)
    Thread(target=worker, daemon=True).start()
    if initial_path is not None:
        root.after(0, lambda: start(initial_path))
    root.after(5, refresh)
    root.mainloop()
