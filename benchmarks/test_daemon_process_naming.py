import os
import pytest
from fastapi.testclient import TestClient

from tpm_mlx.server import app
from tpm_mlx.utils import set_process_title, update_process_title
from tpm_mlx import state


def test_update_process_title():
    """Validates that update_process_title formats the proctitle correctly."""
    title = update_process_title(port=2505, models=["vid:Wan2.2-T2V-A14B-MLX"])
    assert title == "tpm-mlx:2505 [vid:Wan2.2-T2V-A14B-MLX]"

    title_idle = update_process_title(port=2506, models=[])
    assert title_idle == "tpm-mlx:2506 [idle]"


def test_get_daemon_status_endpoint():
    """Validates that GET /v1/status returns port, pid, and active models."""
    client = TestClient(app)
    os.environ["TPM_PORT"] = "2505"

    resp = client.get("/v1/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["port"] == 2505
    assert "pid" in data
    assert "process_title" in data
    assert "active_models" in data
    assert "active_memory_gb" in data


def test_tpm_ps_cli():
    """Validates the tpm ps CLI command output."""
    from click.testing import CliRunner
    from tpm_mlx.cli import main

    runner = CliRunner()
    result = runner.invoke(main, ["ps"])
    assert result.exit_code == 0
    # Either prints the table or "No active TPM-MLX server daemons found."
    assert "TPM-MLX" in result.output

