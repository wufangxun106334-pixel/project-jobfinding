"""Pretty-print the /match/explain JSON response read from stdin."""
import json
import sys


def main() -> int:
    try:
        d = json.load(sys.stdin)
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON from API: {exc}", file=sys.stderr)
        return 1

    if "explanations" not in d:
        print(d)
        return 1

    ex = {e.get("job_id"): e for e in d["explanations"]}
    for m in d["matches"]:
        e = ex.get(m["job_id"], {})
        verdict = e.get("apply_verdict", "?")
        flag = "  EXPIRED" if e.get("expired") else ""
        rerank = f"  rerank={m['rerank_score']:.3f}" if m.get("rerank_score") is not None else ""
        print(
            f"\n== [{verdict}] {m.get('title')} @ {m.get('company')} "
            f"[{m.get('job_id')}] ({m.get('status', 'new')})"
        )
        print(
            f"  fit={e.get('fit_score')}/100  sim={m.get('score', 0):.3f}{rerank}"
            f"  deadline={e.get('deadline')}{flag}"
        )
        if m.get("url"):
            print(f"  url: {m['url']}")
        blockers = e.get("hard_blockers") or []
        if blockers:
            print("  hard_blockers:")
            for b in blockers:
                print(f"    - {b.get('requirement')}  (quote: \"{b.get('jd_quote')}\")")
        visa = e.get("visa_sponsorship", "unknown")
        visa_q = e.get("visa_quote")
        print(f"  visa: {visa}" + (f'  (quote: "{visa_q}")' if visa_q else ""))
        print("  matched:", ", ".join(e.get("matched_skills") or []))
        if e.get("ats_keyword_gaps"):
            print("  ats_gaps:", ", ".join(e["ats_keyword_gaps"]))
        print("  missing:", ", ".join(e.get("missing_skills") or []))
        print("  why:", e.get("reason", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
