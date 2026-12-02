import os
from pathlib import Path

import pytest


@pytest.fixture
def local_embedding_model():
    configured = os.environ.get("OURO_MCP_TEST_LOCAL_MODEL")
    model = (Path(configured).expanduser() if configured else
             Path(__file__).resolve().parents[1] / "ouroboros_mcp/resources/models/all-MiniLM-L6-v2")
    if not (model / "modules.json").is_file() or not any(
        (model / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
    ):
        pytest.skip("offline integration test needs OURO_MCP_TEST_LOCAL_MODEL")
    return str(model.resolve())
