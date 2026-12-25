import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.models.network import embed, pixels


def decode(raw):
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("Image exceeds 16 megapixels.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Use a readable JPEG, PNG or WebP image.") from exc


class Vision:
    def __init__(self, model, config):
        self.model = model
        self.pre = config["preprocessing"]
        cv2.setNumThreads(1)
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(str(path))
        if self.detector.empty():
            raise RuntimeError("OpenCV frontal face detector is missing.")

    def detect(self, image):

        gray = image.convert("L")
        gray.thumbnail((720, 720))
        boxes = self.detector.detectMultiScale(
            np.asarray(gray), scaleFactor=1.1, minNeighbors=5, minSize=(36, 36)
        )

        sx, sy = image.width / gray.width, image.height / gray.height
        return [
            [round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)]
            for x, y, w, h in sorted(boxes, key=lambda b: -int(b[2]))
        ]

    def encode(self, image, boxes):
        size = self.pre["size"]
        crops = [
            np.asarray(image.crop(b).resize((size, size), Image.Resampling.BILINEAR))
            for b in boxes
        ]
        x = pixels(torch.from_numpy(np.stack(crops)), self.pre["scale"])
        return embed(self.model, x)

    def single(self, image):
        boxes = self.detect(image)
        if len(boxes) != 1:
            raise ValueError(
                f"Found {len(boxes)} faces. Use one clear front-facing person per photo."
            )
        return self.encode(image, boxes)[0]
