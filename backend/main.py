import logging
import os
import sqlite3
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from backend.service import Service
from backend.video import analyze
from src.recognition.vision import decode
from src.recognition.matching import cutoff
from src.settings import ROOT, OUT, read

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(2)
    db = Path(os.environ.get("FACE_DB", ROOT / "runtime/gallery.sqlite"))
    app.state.service = Service(db)
    log.info("Loaded %s on %s", app.state.service.cfg["experiment"], app.state.service.device)
    yield
    app.state.service.live.clear()


app = FastAPI(title="Iris · Face recognition lab", lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def local_only(request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != str(request.base_url).rstrip("/") and request.method != "GET":
        return JSONResponse({"detail": "Use the app from its local address."}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(Exception)
async def unexpected(request, exc):
    log.exception("Processing failed for %s", request.url.path)
    return JSONResponse({"detail": "Processing failed. Check the server log."}, status_code=500)


def read_upload(file, mb=10):
    raw = file.file.read(mb * 1024**2 + 1)
    if len(raw) > mb * 1024**2:
        raise HTTPException(413, f"File exceeds {mb} MB.")
    return raw


@app.get("/api/health")
def health():

    s = app.state.service
    with s.lock:
        count = len(s.gallery.people())
        return dict(
            status="ready",
            model=s.cfg["experiment"],
            epoch=s.cfg["epoch"],
            dim=s.cfg["model"]["dim"],
            gallery_size=count,
            device=s.device,
            requests=s.requests,
            inferences=s.inferences,
            activity=list(s.activity),
            cutoff=cutoff(s.cfg, count) if count else None,
            verification=read(OUT / "test.json") if (OUT / "test.json").exists() else None,
        )


@app.post("/api/image")
def image(file: UploadFile):
    return app.state.service.frame(decode(read_upload(file)))


@app.post("/api/live")
def live(
    file: UploadFile,
    session: str = Query(min_length=8, max_length=64, pattern="^[a-zA-Z0-9_-]+$"),
    skip: int = Query(3, ge=2, le=4),
):
    return app.state.service.frame(decode(read_upload(file)), session, skip)


@app.post("/api/video")
def video(file: UploadFile, skip: int = Query(3, ge=2, le=4)):
    if file.size and file.size > 80 * 1024**2:
        raise HTTPException(413, "Clip exceeds 80 MB.")
    return analyze(file.file, skip, app.state.service)


@app.get("/api/gallery")
def gallery():
    return app.state.service.gallery.people()


@app.post("/api/enrol", status_code=201)
def enrol(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = " ".join(unicodedata.normalize("NFKC", name).split())
    if (
        not 1 <= len(name) <= 60
        or name.casefold() == "unknown"
        or not all(c.isalnum() or c in " .'-" for c in name)
    ):
        raise ValueError("Enter a name with 1–60 characters. Unknown is reserved.")
    if not 2 <= len(files) <= 8:
        raise ValueError("Choose 2–8 different photos of the same person.")

    s = app.state.service
    with s.lock:
        people = s.gallery.people()
        if any(p["name"].casefold() == name.casefold() for p in people):
            raise HTTPException(409, "That name is already enrolled.")
        if len(people) >= 40:
            raise ValueError("The calibrated gallery supports up to 40 people.")

        vectors = []
        for i, f in enumerate(files, 1):
            try:
                vector = s.vision.single(decode(read_upload(f)))
            except ValueError as exc:
                raise ValueError(f"Photo {i} · {exc}") from exc
            if any(((vector - v) ** 2).sum() < 1e-7 for v in vectors):
                raise ValueError("Repeated photo. Choose different views of the same person.")
            vectors.append(vector)
        try:
            person_id = s.gallery.add(name, vectors)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "That name already exists.") from exc

        s.live.clear()
        s.record("Enrolment", f"Added a person · {len(files)} photos")
    return dict(id=person_id, name=name, samples=len(files))


@app.delete("/api/gallery/{person_id}")
def remove(person_id: int):

    s = app.state.service
    with s.lock:
        if not s.gallery.delete(person_id):
            raise HTTPException(404, "Person not found.")

        s.live.clear()
        s.record("Gallery", "Removed a person")
    return {"deleted": person_id}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="dashboard")
