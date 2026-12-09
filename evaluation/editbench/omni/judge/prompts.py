"""Approved English messages shared by the HTTP and batch inference paths."""

import json
import re
from pathlib import Path

PROMPTS = json.loads(Path(__file__).with_name("prompts_en.json").read_text())
LABELS = PROMPTS["labels"]
SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "edit_evidence": {"type": "string", "minLength": 1},
        "preservation_evidence": {"type": "string", "minLength": 1},
        "instruction_following": {"type": "integer", "enum": list(range(6))},
        "preservation": {"type": "integer", "enum": list(range(6))},
    },
    "required": ["edit_evidence", "preservation_evidence", "instruction_following", "preservation"],
    "additionalProperties": False,
}


def render(name, values):
    return re.sub(r"\{\{(\w+)\}\}", lambda match: values[match[1]], PROMPTS[name])
