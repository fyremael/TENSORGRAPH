"""
End-to-End API Tests for TENSORGRAPH Studio (FastAPI Live Compiler Workbench).
==============================================================================
Verifies every Studio endpoint:
  - GET  / (UI HTML)
  - GET  /api/health
  - POST /api/compile (all 4 interactive presets)
  - POST /api/infer/{session_id}
  - GET  /api/export/python/{session_id}
  - GET  /api/export/certificate/{session_id}
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")
fastapi_testclient = pytest.importorskip("fastapi.testclient")
TestClient = fastapi_testclient.TestClient

from tensorgraph.studio.server import app

client = TestClient(app)


def test_studio_index_and_health():
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "TENSORGRAPH STUDIO" in r_html.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "operational"
    assert data["device"] in ("CPU", "CUDA")


@pytest.mark.parametrize(
    "preset,extra_params",
    [
        ("deltanet_hybrid", {"layers": 2, "seq_len": 128, "dim": 64, "lora_rank": 8}),
        ("linear_attn", {"seq_len": 256, "head_dim": 16}),
        ("lora_adapter", {"dim": 128, "lora_rank": 16}),
        ("resnet_block", {"channels": 16}),
    ],
)
def test_studio_compile_infer_and_export(preset: str, extra_params: dict):
    payload = {"preset": preset, **extra_params}
    r_comp = client.post("/api/compile", json=payload)
    assert r_comp.status_code == 200, r_comp.text
    res = r_comp.json()

    assert res["preset"] == preset
    assert res["allclose"] is True
    assert res["speedup"] > 0
    assert len(res["nodes_before"]) > 0
    assert len(res["nodes_after"]) > 0
    sid = res["session_id"]

    # Live inference on fresh random tensors
    r_inf = client.post(f"/api/infer/{sid}")
    assert r_inf.status_code == 200
    inf = r_inf.json()
    assert inf["allclose"] is True
    assert len(inf["preview_compiled"]) > 0

    # Export optimized Python FX code
    r_py = client.get(f"/api/export/python/{sid}")
    assert r_py.status_code == 200
    assert "def forward" in r_py.text

    # Export JSON audit certificate
    r_cert = client.get(f"/api/export/certificate/{sid}")
    assert r_cert.status_code == 200
    cert = r_cert.json()
    assert cert["schema"] == "tensorgraph.audit.v1"
    assert cert["verification"]["allclose_passed"] is True
