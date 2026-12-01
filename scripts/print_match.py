"""Pretty-print the /match/explain JSON response read from stdin."""
import json
import sys

d = json.load(sys.stdin)
if "explanations" not in d:
    print(d)
    sys.exit(1)
ex = {e.get("job_id"): e for e in d["explanations"]}
for m in d["matches"]:
    e = ex.get(m["job_id"], {})
    flag = "  EXPIRED" if e.get("expired") else ""
    print(f"\n== {m.get('title')} @ {m.get('company')}  score={m.get('score', 0):.3f}"
          f"  fit={e.get('fit_score')}  deadline={e.get('deadline')}{flag}")
    print("  matched:", ", ".join(e.get("matched_skills", [])))
    print("  missing:", ", ".join(e.get("missing_skills", [])))
    print("  why:", e.get("reason", ""))
