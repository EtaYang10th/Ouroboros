"""ScienceWorld's task-owned native environment capability."""

from .scienceworld_action import DESCRIPTION, INPUT_SCHEMA, __TOOL_META__


def create_scienceworld_tool():
    """Return metadata for registration through the standard seed registrar."""
    return dict(__TOOL_META__)


__all__ = ["DESCRIPTION", "INPUT_SCHEMA", "create_scienceworld_tool"]
