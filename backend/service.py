import time
from collections import deque, OrderedDict
from datetime import datetime, timezone
from threading import Lock

import numpy as np

from src.recognition.matching import cutoff, load_encoder, nearest
from src.recognition.vision import Vision
from backend.gallery import Gallery


def smooth(old, new):
    # Smooth only nearby boxes with the same label.
    available = list(old)
    for face in new:
        x, y, r, b = face["box"]
        candidates = [f for f in available if f["name"] == face["name"]]
        if not candidates:
            continue

        def shift(f):
            return abs(f["box"][0] - x) + abs(f["box"][1] - y)

        last = min(candidates, key=shift)
        if shift(last) < 0.55 * (r - x):
            face["box"] = [round(0.3 * i + 0.7 * j) for i, j in zip(last["box"], face["box"])]
            available.remove(last)
    return new


class Service:
    def __init__(self, path):
        model, self.cfg = load_encoder()
        self.device = str(next(model.parameters()).device)
        self.vision = Vision(model, self.cfg)
        self.gallery = Gallery(path, self.cfg["weights_sha256"])
        self.lock = Lock()
        self.live = OrderedDict()
        self.activity = deque(maxlen=8)
        self.requests = 0
        self.inferences = 0

    def record(self, kind, detail):
        self.activity.appendleft(
            dict(kind=kind, detail=detail, time=datetime.now(timezone.utc).isoformat())
        )

    def recognize(self, image, gallery):
        names, centers = gallery
        boxes = self.vision.detect(image)
        self.inferences += 1
        if not boxes:
            return []

        z = self.vision.encode(image, boxes)
        if not names:
            return [
                dict(box=b, name="Unknown", distance=None, similarity=None, threshold=None)
                for b in boxes
            ]

        idx, d = nearest(z, centers)
        limit = cutoff(self.cfg, len(names))
        return [
            dict(
                box=b,
                name=names[i] if v <= limit else "Unknown",
                distance=float(v),
                similarity=round(100 * (1 - float(v) / 4), 1),
                threshold=limit,
            )
            for b, i, v in zip(boxes, idx, d)
        ]

    def frame(self, image, session=None, skip=1):
        start = time.perf_counter()
        with self.lock:
            self.requests += 1
            old = self.live.pop(session, None)
            # Reset cached boxes when the stream changes or goes idle.
            if (
                not old
                or old["size"] != image.size
                or start - old["ts"] > 3
                or old["skip"] != skip
            ):
                old = dict(count=0, faces=[])

            count = old["count"]
            processed = count % skip == 0
            faces = old["faces"]
            if processed:
                faces = smooth(faces, self.recognize(image, self.gallery.vectors()))

            if session:
                if len(self.live) >= 16:
                    self.live.popitem(last=False)
                self.live[session] = dict(
                    count=count + 1, faces=faces, size=image.size, ts=start, skip=skip
                )
                if count == 0:
                    self.record("Webcam", f"Live session · every {skip} frames")
            else:
                self.record("Image", f"{len(faces)} face(s) detected")
        return dict(
            width=image.width,
            height=image.height,
            faces=faces,
            processed=processed,
            frame=count,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
