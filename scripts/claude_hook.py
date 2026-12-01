"""Claude Code PostToolUse hook: keep the RAG matcher in the job-hunt loop.

- A JD file under data/jds/ is written or edited  -> re-ingest, then match the default SWE CV.
- A tailored CV is built with cv_template/build.sh -> match that PDF against all JDs.
The result goes back to Claude as additionalContext. Never blocks: always exits 0.
"""
import json
import os
import signal
import time
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
JDS = PROJECT / "data" / "jds"
JF = str(PROJECT / "scripts" / "jf.sh")
DEFAULT_CV = Path.home() / "Documents/Jobfind/CV_Alex_Wu_SWE_2026.pdf"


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


def ensure_up():
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        if code_newer_than_api():
            restart_api()
        return None
    except Exception:
        pass
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        return "Docker is not running; start Docker Desktop, then run scripts/jf.sh start."
    run("start", timeout=60)
    return None


def built_pdf(cmd):
    try:
        toks = shlex.split(cmd)
    except ValueError:
        return None
    for i, t in enumerate(toks):
        if t.endswith("cv_template/build.sh") and i + 2 < len(toks):
            return Path(toks[i + 2]).expanduser()
    return None


def main():
    d = json.load(sys.stdin)
    tool, ti = d.get("tool_name"), d.get("tool_input", {})
    action, pdf = None, None
    if tool in ("Write", "Edit"):
        f = Path(ti.get("file_path", ""))
        if f.suffix == ".md" and JDS in f.parents:
            action, pdf = "ingest", DEFAULT_CV
    elif tool == "Bash":
        cmd = ti.get("command", "")
        pdf = built_pdf(cmd)
        if pdf:
            action = "match"
        elif str(JDS) in cmd and "jf.sh ingest" not in cmd:
            action, pdf = "ingest", DEFAULT_CV
    if not action:
        return
    err = ensure_up()
    if err:
        out = f"[jobfinding hook] skipped: {err}"
    else:
        parts = []
        if action == "ingest":
            parts.append(run("ingest"))
        if pdf and pdf.exists():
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
