"""FastAPI app: upload a mix and a reference, get the analysis and findings back as JSON.

Stem separation takes minutes, so analysis runs as a background job the page polls.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .pipeline import run

WEB = Path(__file__).resolve().parent.parent / "web"
MAX_BYTES = 200 * 1024 * 1024

app = FastAPI(title="Mix Reference Analyzer")
JOBS: dict[str, dict] = {}
_lock = threading.Lock()  # one separation at a time; models are big


def _save(upload: UploadFile, folder: str) -> str:
    suffix = Path(upload.filename or "audio").suffix[:8]
    path = os.path.join(folder, f"{os.urandom(6).hex()}{suffix}")
    with open(path, "wb") as fh:
        shutil.copyfileobj(upload.file, fh, length=1024 * 1024)
    if os.path.getsize(path) > MAX_BYTES:
        raise HTTPException(413, "File too large (200 MB max).")
    return path


def _work(job_id: str, mix_path: str, ref_path: str, names: tuple[str, str], stems: str, tmp: str):
    job = JOBS[job_id]

    def progress(msg: str):
        job["progress"] = msg

    try:
        with _lock:
            job["result"] = run(mix_path, ref_path, names=names, stems=stems, progress=progress)
        job["status"] = "done"
    except Exception as exc:  # report, don't crash the server
        traceback.print_exc()
        job["status"], job["error"] = "error", str(exc)
    finally:
        job["elapsed_sec"] = round(time.time() - job["started"], 1)
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/jobs")
def create_job(mix: UploadFile = File(...), reference: UploadFile = File(...), stems: str = Form("best")):
    if stems == "quality":
        stems = "best"
    if stems not in ("off", "fast", "best"):
        raise HTTPException(400, "stems must be off, fast or best")
    tmp = tempfile.mkdtemp(prefix="mixref-")
    mix_path, ref_path = _save(mix, tmp), _save(reference, tmp)
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "progress": "Queued…", "started": time.time()}
    threading.Thread(target=_work, daemon=True, args=(
        job_id, mix_path, ref_path, (mix.filename or "Your mix", reference.filename or "Reference"), stems, tmp,
    )).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such job")
    return {k: v for k, v in job.items() if k != "started"}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
