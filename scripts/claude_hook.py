"""Claude Code PostToolUse hook: keep the RAG matcher in the job-hunt loop.

- A JD file under data/jds/ is written or edited  -> re-ingest, then score the default CV on that JD only
  (Go / No-Go gate input: fit, verdict, hard blockers, deadline).
- A CV is built with cv_template/build.sh -> if the body has <!--JOB: <job_id>-->, score that JD only
  (score_after); otherwise match the PDF against all JDs.
The result goes back to Claude as additionalContext. Never blocks: always exits 0.
"""
import json
import re
import os
import signal
import time
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

SERVICE_NAME = "jobfinding-rag-matcher"

PROJECT = Path(__file__).resolve().parent.parent
JDS = PROJECT / "data" / "jds"
JF = str(PROJECT / "scripts" / "jf.sh")
DEFAULT_CV = Path(
    os.environ.get("JF_DEFAULT_CV", str(Path.home() / "Documents/Jobfind/CV_Alex_Wu_SWE_2026.pdf"))
).expanduser()


def run(*args, timeout=150):
    p = subprocess.run([JF, *args], cwd=PROJECT, capture_output=True, text=True, timeout=timeout)
    return (p.stdout + p.stderr).strip()


PIDFILE = Path("/tmp/jf-api.pid")


def code_newer_than_api():
    """True if app/*.py changed after the running API was started (the code is still being edited)."""
    if not PIDFILE.exists():
        return False
    started = PIDFILE.stat().st_mtime
    return any(f.stat().st_mtime > started for f in (PROJECT / "app").glob("*.py"))


def restart_api():
    try:
        os.kill(int(PIDFILE.read_text().strip()), signal.SIGTERM)
        time.sleep(1)
    except Exception:
        pass
    PIDFILE.unlink(missing_ok=True)
    run("start", timeout=60)


def probe_health(timeout=2) -> tuple[str, dict | None]:
    """Probe localhost:8000/health and classify as 'ok', 'db_down', 'foreign', or 'down'."""
    status: int | None = None
    raw = b""
    try:
        with urllib.request.urlopen("http://localhost:8000/health", timeout=timeout) as resp:
            status = resp.status
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            raw = exc.read()
        except Exception:
            raw = b""
    except (urllib.error.URLError, TimeoutError, OSError):
        return "down", None

    try:
        data = json.loads(raw.decode("utf-8")) if raw else None
    except (ValueError, UnicodeDecodeError):
        data = None

    if not isinstance(data, dict) or data.get("service") != SERVICE_NAME:
        return "foreign", data if isinstance(data, dict) else None
    if status == 200 and data.get("status") == "ok" and data.get("db") == "ok":
        return "ok", data
    return "db_down", data


def wait_healthy(max_wait=10.0) -> bool:
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        state, _ = probe_health(timeout=2)
        if state == "ok":
            return True
        time.sleep(0.5)
    return False


def ensure_up():
    state, _ = probe_health(timeout=2)
    if state == "ok":
        if code_newer_than_api():
            restart_api()
            if not wait_healthy(max_wait=10.0):
                return "API restarted but /health is still not ok (check /tmp/jf-api.log)."
        return None
    if state == "foreign":
        return "Port 8000 is occupied by another service (not jobfinding-rag-matcher)."
    if state == "db_down":
        subprocess.run(
            ["brew", "services", "start", "postgresql@18"],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if code_newer_than_api():
            restart_api()
        if not wait_healthy(max_wait=15.0):
            return "Postgres started but /health is still degraded (check /tmp/jf-api.log)."
        return None
    run("start", timeout=60)
    if not wait_healthy(max_wait=10.0):
        return "Started service, but /health is not ready (check /tmp/jf-api.log)."
    return None


def built_pdf(cmd):
    """Return (pdf, job_id) for a build.sh call; job_id comes from <!--JOB: id--> in the body."""
    try:
        toks = shlex.split(cmd)
    except ValueError:
        return None, None
    for i, t in enumerate(toks):
        if t.endswith("cv_template/build.sh") and i + 2 < len(toks):
            body = Path(toks[i + 1]).expanduser()
            job = None
            try:
                m = re.search(r"<!--\s*JOB:\s*([\w.-]+)\s*-->", body.read_text(encoding="utf-8"))
                job = m.group(1) if m else None
            except OSError:
                pass
            return Path(toks[i + 2]).expanduser(), job
    return None, None


def jd_id(f: Path) -> str:
    """id from the JD front-matter, falling back to the filename stem (same rule as app.ingest)."""
    try:
        m = re.search(r"^id:\s*(\S+)\s*$", f.read_text(encoding="utf-8").split("\n---", 1)[0], re.M)
        if m:
            return m.group(1).strip("'\"")
    except OSError:
        pass
    return f.stem


def main():
    d = json.load(sys.stdin)
    tool, ti = d.get("tool_name"), d.get("tool_input", {})
    action, pdf, job = None, None, None
    if tool in ("Write", "Edit"):
        f = Path(ti.get("file_path", ""))
        if f.suffix == ".md" and JDS in f.parents:
            action, job = "ingest", jd_id(f)
    elif tool == "Bash":
        cmd = ti.get("command", "")
        pdf, job = built_pdf(cmd)
        if pdf and pdf.name.upper().startswith("CL_"):
            return  # cover letters are linted by build.sh but never scored (scores are CV-only)
        if pdf:
            action = "match"
        elif str(JDS) in cmd and "jf.sh ingest" not in cmd:
            action, pdf = "ingest", None
    if not action:
        return
    err = ensure_up()
    if err:
        out = f"[jobfinding hook] skipped: {err}"
    else:
        parts = []
        if action == "ingest":
            parts.append(run("ingest"))
            if job and DEFAULT_CV.exists():
                parts.append(f"GATE score_before ({DEFAULT_CV.name} on {job}) -> apply the Go / No-Go gate in AGENTS.md:\n"
                             + run("score", job, str(DEFAULT_CV)))
        if pdf and pdf.exists():
            if job:
                parts.append(f"score_after ({pdf.name} on {job}):\n" + run("score", job, str(pdf)))
            else:
                parts.append(f"Match for {pdf.name}:\n" + run("match", str(pdf), "5"))
        out = "[jobfinding hook]\n" + "\n".join(parts)
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": out[:6000]}}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never block the tool call
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse",
                                                 "additionalContext": f"[jobfinding hook] error: {e}"}}))
    sys.exit(0)
