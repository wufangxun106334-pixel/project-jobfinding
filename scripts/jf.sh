#!/bin/zsh
# Daily job-hunt helper for the RAG matcher.
#   scripts/jf.sh start                        start db + API (http://localhost:8000/docs)
#   scripts/jf.sh new <id>                     create data/jds/<id>.md from template, then paste the JD in
#   scripts/jf.sh ingest                       (re)embed all JDs (upsert, safe to rerun)
#   scripts/jf.sh match <cv.md|txt|pdf> [k] [rerank]  top-k JDs + LLM diagnosis (rerank: true|false, default true)
#   scripts/jf.sh status <job_id> <status>     mark job status (new|saved|applied|oa|interview|rejected|skipped|offer)
#   scripts/jf.sh stop                         stop API and db
set -e
cd "${0:A:h}/.."
PY=.venv/bin/python
case "$1" in
  start)
    PGB=/opt/homebrew/opt/postgresql@18/bin
    $PGB/pg_isready -q -h localhost || brew services start postgresql@18 >/dev/null
    until $PGB/pg_isready -q -h localhost; do sleep 1; done
    if [ -f /tmp/jf-api.pid ] && kill -0 "$(cat /tmp/jf-api.pid)" 2>/dev/null; then
      echo "API already running (pid $(cat /tmp/jf-api.pid))"
    else
      nohup .venv/bin/uvicorn app.main:app --port 8000 > /tmp/jf-api.log 2>&1 &
      echo $! > /tmp/jf-api.pid
    fi
    i=0
    until curl -sf localhost:8000/health; do
      i=$((i + 1))
      if [ "$i" -ge 20 ]; then
        echo "\nAPI failed to become healthy (check /tmp/jf-api.log)" >&2
        exit 1
      fi
      sleep 0.5
    done
    echo ;;
  new)
    [ -n "$2" ] || { echo "usage: jf.sh new <id>"; exit 1; }
    f="data/jds/$2.md"; [ -e "$f" ] && { echo "exists: $f"; exit 1; }
    cat > "$f" <<T
---
id: $2
title: $2
company: 
location: 
deadline: 
url: 
source: 
---
## Job description
(paste the full JD here)
T
    echo "created $f"; open -e "$f" ;;
  ingest)
    $PY -m app.ingest data/jds ;;
  match)
    [ -f "$2" ] || { echo "usage: jf.sh match <cv.md|txt|pdf> [k] [rerank]"; exit 1; }
    k="${3:-5}"
    rerank="${4:-true}"
    case "$2" in
      *.md|*.txt)
        cv_stream() { cat "$1"; } ;;
      *.pdf)
        command -v pdftotext >/dev/null 2>&1 || { echo "pdftotext not found; install poppler or pass a .md/.txt CV" >&2; exit 1; }
        cv_stream() { pdftotext -layout "$1" -; } ;;
      *)
        echo "unsupported CV format: $2 (expected .md, .txt, or .pdf)" >&2; exit 1 ;;
    esac
    cv_stream "$2" | $PY -c 'import json,sys;print(json.dumps({"cv_text":sys.stdin.read(),"k":int(sys.argv[1]),"rerank":sys.argv[2].lower()=="true"}))' "$k" "$rerank" \
      | curl -sS --fail-with-body localhost:8000/match/explain -H 'content-type: application/json' -d @- \
      | $PY scripts/print_match.py ;;
  score)
    # jf.sh score <job_id> <cv.md|txt|pdf>  — score one JD only (gate before tailoring)
    [ -n "$2" ] && [ -f "$3" ] || { echo "usage: jf.sh score <job_id> <cv.md|txt|pdf>"; exit 1; }
    case "$3" in *.pdf) txt=$(pdftotext -layout "$3" -) ;; *) txt=$(cat "$3") ;; esac
    print -r -- "$txt" | $PY -c 'import json,sys;print(json.dumps({"cv_text":sys.stdin.read(),"k":1,"rerank":False,"include_expired":True,"exclude_statuses":[],"job_ids":[sys.argv[1]]}))' "$2" \
      | curl -sS --fail-with-body localhost:8000/match/explain -H 'content-type: application/json' -d @- \
      | $PY scripts/print_match.py ;;
  status)
    [ -n "$2" ] && [ -n "$3" ] || { echo "usage: jf.sh status <job_id> <status>"; exit 1; }
    curl -sS --fail-with-body -X PATCH "localhost:8000/jobs/$2/status" \
      -H 'content-type: application/json' \
      -d "{\"status\":\"$3\"}"
    echo ;;
  stop)
    if [ -f /tmp/jf-api.pid ]; then
      kill "$(cat /tmp/jf-api.pid)" 2>/dev/null || true
      rm -f /tmp/jf-api.pid
    fi
    ;;  # native Postgres stays up (brew services)
  *) sed -n '2,9p' "$0" ;;
esac
