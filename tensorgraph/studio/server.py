"""
TENSORGRAPH Studio — FastAPI Web Server.
========================================
Serves the live interactive compiler workbench, inference playground, and
one-click Python FX & JSON Audit Certificate exports.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .engine import compile_preset, get_session, run_live_inference

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="TENSORGRAPH Studio",
    description="Grand Challenge Labs — Live Interactive Algebraic Compiler Workbench",
    version="0.6.0",
)


class CompileRequest(BaseModel):
    preset: str = Field(default="deltanet_hybrid")
    layers: int = Field(default=4, ge=1, le=12)
    dim: int = Field(default=128, ge=32, le=512)
    seq_len: int = Field(default=256, ge=8, le=1024)
    head_dim: int = Field(default=32, ge=8, le=128)
    lora_rank: int = Field(default=16, ge=4, le=64)
    channels: int = Field(default=32, ge=8, le=64)
    batch_size: int = Field(default=2, ge=1, le=16)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    has_cuda = torch.cuda.is_available()
    return {
        "status": "operational",
        "device": "CUDA" if has_cuda else "CPU",
        "gpu_name": torch.cuda.get_device_name(0) if has_cuda else "CPU",
        "pytorch_version": torch.__version__,
    }


@app.post("/api/compile")
def api_compile(req: CompileRequest) -> dict[str, Any]:
    try:
        return compile_preset(req.preset, req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/infer/{session_id}")
def api_infer(session_id: str) -> dict[str, Any]:
    try:
        return run_live_inference(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/export/python/{session_id}")
def api_export_python(session_id: str) -> PlainTextResponse:
    try:
        sess = get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    header = (
        f'"""\n'
        f"TENSORGRAPH Studio — Exported Optimized PyTorch FX Forward Pass\n"
        f"Session : {sess.session_id}\n"
        f"Preset  : {sess.preset}\n"
        f"Params  : {sess.params}\n"
        f"Verified: allclose={sess.certificate['verification']['allclose_passed']} "
        f"(max_diff={sess.certificate['verification']['max_abs_diff']:.2e})\n"
        f'"""\n'
        f"import operator\n"
        f"import torch\n\n"
    )
    body = header + sess.fx_code_after + "\n"
    return PlainTextResponse(
        content=body,
        headers={
            "Content-Disposition": f'attachment; filename="tensorgraph_{sess.preset}_{sess.session_id}.py"'
        },
    )


@app.get("/api/export/certificate/{session_id}")
def api_export_certificate(session_id: str) -> JSONResponse:
    try:
        sess = get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return JSONResponse(
        content=json.loads(json.dumps(sess.certificate)),
        headers={
            "Content-Disposition": f'attachment; filename="tensorgraph_audit_{sess.preset}_{sess.session_id}.json"'
        },
    )


def run_studio(host: str = "127.0.0.1", port: int = 8780) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")
