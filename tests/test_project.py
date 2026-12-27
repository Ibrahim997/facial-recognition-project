"""Run with python -m unittest discover -s tests. Uses a temporary gallery."""

import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from src.settings import ART, DATA, OUT, read
from src.training.mining import categories, triplet_loss, mine
from src.recognition.matching import load_encoder, nearest, cutoff
from src.models.network import embed
from src.recognition.vision import Vision, decode


def blank():
    buf = io.BytesIO()
    Image.new("RGB", (250, 250), "gray").save(buf, "PNG")
    return buf.getvalue()


def clip(image, count=9):
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as movie:
        track = movie.add_stream("mpeg4", rate=10)
        track.cctx.width = image.width
        track.cctx.height = image.height
        track.cctx.pix_fmt = "yuv420p"
        for _ in range(count):
            for packet in track.encode(av.VideoFrame.from_image(image)):
                movie.mux(packet)
        for packet in track.encode():
            movie.mux(packet)
    return buf.getvalue()


def sample_photos():
    with zipfile.ZipFile(DATA / "lfw.zip") as archive:
        paths = sorted(p for p in archive.namelist() if p.endswith(".jpg"))
        test = set(read(ART / "splits.json")["test"])
        counts = read(OUT / "dataset.json")["counts"]
        who = max(test, key=lambda n: (counts[n], n))
        model, cfg = load_encoder("cpu")
        vision = Vision(model, cfg)
        photos = []
        for p in paths:
            if Path(p).parent.name == who:
                raw = archive.read(p)
                if len(vision.detect(decode(raw))) == 1:
                    photos.append(raw)
                if len(photos) == 3:
                    return photos
    raise AssertionError("Expected three single-face test photos")


class MathTests(unittest.TestCase):
    def test_split(self):
        parts = read(ART / "splits.json")
        names = sum(parts.values(), [])
        self.assertEqual(sorted(names), read(ART / "identities.json"))
        self.assertEqual(len(set(names)), 5749)

    def test_mining(self):
        ap = torch.full((4,), 0.5)
        an = torch.tensor([0.1, 0.5, 0.6, 0.7])
        eligible = categories(ap, an, 0.2)
        self.assertEqual(eligible["hard"].tolist(), [True, True, False, False])
        self.assertEqual(eligible["semi-hard"].tolist(), [False, False, True, False])
        self.assertEqual(eligible["easy"].tolist(), [False, False, False, True])
        self.assertAlmostEqual(triplet_loss(ap, an, 0.2).item(), 0.225, 6)
        z = torch.tensor([[0.0], [0.1], [2.0], [2.1]])
        labels = torch.tensor([0, 0, 1, 1])
        self.assertIsNone(mine(z, labels, "hard", 0.2)[0])
        self.assertEqual(mine(z, labels, "easy", 0.2)[2:], (4, 0))

    def test_encoder(self):
        net, cfg = load_encoder("cpu")
        with torch.no_grad():
            z = embed(net, torch.randn(3, 3, 40, 40))
        self.assertEqual(z.shape, (3, 128))
        np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)

        idx, d = nearest(z, z)
        np.testing.assert_array_equal(idx, [0, 1, 2])
        self.assertTrue((d == 0).all())
        self.assertEqual(cutoff(cfg, 3), cfg["gallery_thresholds"]["5"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patcher = patch.dict(os.environ, FACE_DB=str(Path(temp.name) / "gallery.sqlite"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_input(self):

        with TestClient(app) as c:
            self.assertEqual(c.get("/").status_code, 200)
            self.assertEqual(c.get("/api/health").json()["status"], "ready")
            self.assertEqual(
                c.post("/api/image", files={"file": ("a.png", blank())}).json()["faces"], []
            )
            self.assertEqual(
                c.post("/api/image", files={"file": ("a", "bad")}).status_code, 422
            )
            self.assertEqual(
                c.post("/api/video", files={"file": ("a", "bad")}).status_code, 422
            )
            self.assertEqual(
                c.post(
                    "/api/enrol", data={"name": "Unknown"}, files={"files": ("a", blank())}
                ).status_code,
                422,
            )
            self.assertEqual(c.delete("/api/gallery/999").status_code, 404)

    def test_frame_skip(self):

        with TestClient(app) as c:
            mp4 = clip(decode(blank()))

            for skip in (2, 3, 4):
                expected = [i % skip == 0 for i in range(9)]
                r = c.post(f"/api/video?skip={skip}", files={"file": ("clip.mp4", mp4)})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual([row["processed"] for row in r.json()["timeline"]], expected)
                session = f"testsession{skip}"
                live = [
                    c.post(
                        f"/api/live?session={session}&skip={skip}",
                        files={"file": ("x.png", blank())},
                    ).json()
                    for _ in expected
                ]
                self.assertEqual([r["processed"] for r in live], expected)
            self.assertEqual(
                c.post("/api/video?skip=1", files={"file": ("x", mp4)}).status_code, 422
            )

    @unittest.skipUnless(
        (DATA / "lfw.zip").exists(), "Optional LFW integration test needs the archive"
    )
    def test_gallery_and_stream(self):
        a, b, q = sample_photos()
        files = [("files", ("a.jpg", a)), ("files", ("b.jpg", b))]

        with TestClient(app) as c:
            self.assertEqual(
                c.post("/api/image", files={"file": ("a.jpg", a)}).json()["faces"][0]["name"],
                "Unknown",
            )
            self.assertEqual(
                c.post("/api/enrol", data={"name": "Test"}, files=[files[0]] * 2).status_code,
                422,
            )
            r = c.post("/api/enrol", data={"name": "Test"}, files=files)
            self.assertEqual(r.status_code, 201, r.text)
            key = r.json()["id"]
            self.assertEqual(
                c.post("/api/enrol", data={"name": "  teSt "}, files=files).status_code, 409
            )

        with TestClient(app) as c:
            self.assertEqual(len(c.get("/api/gallery").json()), 1)
            r = c.post("/api/image", files={"file": ("a.jpg", a)}).json()["faces"][0]
            self.assertEqual(r["name"], "Test")
            probe = c.post("/api/image", files={"file": ("q.jpg", q)}).json()["faces"][0]
            self.assertEqual(
                probe["name"], "Test" if probe["distance"] <= probe["threshold"] else "Unknown"
            )

            url = "/api/live?session=facecheck&skip=2"
            live = [
                c.post(url, files={"file": ("face.jpg", raw)}).json()
                for raw in (a, blank(), blank())
            ]
            self.assertEqual(live[0]["faces"], live[1]["faces"])
            self.assertEqual(live[2]["faces"], [])
            r = c.post("/api/video?skip=3", files={"file": ("x.mp4", clip(decode(a)))}).json()
            self.assertTrue(r["timeline"][0]["faces"])
            self.assertEqual(r["timeline"][0]["faces"], r["timeline"][2]["faces"])
            self.assertEqual(c.delete(f"/api/gallery/{key}").status_code, 200)
            self.assertEqual(c.get("/api/gallery").json(), [])
