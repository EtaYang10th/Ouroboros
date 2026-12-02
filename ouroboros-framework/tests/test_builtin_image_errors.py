from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.runtime.builtin_tools import BuiltinTools


@pytest.mark.asyncio
async def test_view_images_returns_error_for_permission_denied(tmp_path, monkeypatch):
    tools = BuiltinTools(SimpleNamespace(work_dir=tmp_path))

    def deny_access(self):
        raise PermissionError("image is not accessible")

    monkeypatch.setattr(Path, "exists", deny_access)
    result = await tools.execute("view_images", {"paths": ["/root/011.jpg"]})
    assert not result.success
    assert "not accessible" in result.output


@pytest.mark.asyncio
async def test_view_images_keeps_accessible_images(tmp_path, monkeypatch):
    tools = BuiltinTools(SimpleNamespace(work_dir=tmp_path))
    accessible = tmp_path / "receipt.jpg"
    accessible.touch()
    original_exists = Path.exists

    def exists(self):
        if str(self) == "/root/011.jpg":
            raise PermissionError("access denied")
        return original_exists(self)

    monkeypatch.setattr(Path, "exists", exists)
    monkeypatch.setattr(tools, "_compose_image_sheet", lambda paths: ("data:image/jpeg;base64,test", len(paths)))
    result = await tools.execute("view_images", {"paths": [str(accessible), "/root/011.jpg"]})
    assert result.success
    assert result.image_data_urls == ["data:image/jpeg;base64,test"]
    assert "Skipped 1" in result.output
