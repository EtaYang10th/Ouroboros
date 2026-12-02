"""Native tool metadata; ScienceWorldExecutor owns the simulator session."""

DESCRIPTION = (
    "Interact with this task's ScienceWorld text simulation. mode=step executes "
    "one exact action, e.g. 'look around', 'open door to kitchen', 'pick up "
    "thermometer', 'focus on water', 'use thermometer on water', 'activate stove', "
    "or a numeric choice after an ambiguity question. mode=look/inventory reads "
    "the room/inventory without advancing time. mode=help lists public action "
    "templates. mode=valid lists current valid actions, optionally filtered by "
    "action text. Results include the official current score and terminal state."
)
INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {
            "type": "string",
            "enum": ["step", "look", "inventory", "help", "valid"],
            "default": "step",
            "description": "Operation to perform; defaults to step.",
        },
        "action": {
            "type": "string",
            "description": "Exact action for step, optional text filter for valid; omitted for other modes.",
        },
    },
    "required": [],
}

__TOOL_META__ = {
    "name": "scienceworld_action",
    "description": DESCRIPTION,
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": INPUT_SCHEMA,
    "tags": ["scienceworld", "environment", "base"],
}
