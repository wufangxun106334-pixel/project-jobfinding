"""Tools exposed to the LLM (tool calling)."""
import json
from datetime import date

from app.db import connect

GET_DEADLINE_TOOL = {
    "name": "get_deadline",
    "description": (
        "Look up the application deadline for a job by its job_id. "
        "Returns the ISO deadline (or null if unknown), days_left, and whether it has expired."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {"job_id": {"type": "string", "description": "The job_id from the context"}},
        "required": ["job_id"],
        "additionalProperties": False,
    },
}


def get_deadline(job_id: str, today: date | None = None) -> dict:
    today = today or date.today()
    with connect() as conn:
        row = conn.execute("SELECT deadline FROM jobs WHERE id = %s", (job_id,)).fetchone()
    if row is None:
        return {"job_id": job_id, "error": "unknown job_id"}
    d: date | None = row[0]
    if d is None:
        return {"job_id": job_id, "deadline": None, "days_left": None, "expired": False}
    return {"job_id": job_id, "deadline": d.isoformat(),
            "days_left": (d - today).days, "expired": d < today}


TOOLS = [GET_DEADLINE_TOOL]
HANDLERS = {"get_deadline": get_deadline}


def run_tool(name: str, args: dict) -> tuple[str, bool]:
    """Returns (json_result, is_error)."""
    fn = HANDLERS.get(name)
    if fn is None:
        return json.dumps({"error": f"unknown tool {name}"}), True
    try:
        return json.dumps(fn(**args)), False
    except Exception as e:  # surface tool failures to the model instead of crashing
        return json.dumps({"error": str(e)}), True
