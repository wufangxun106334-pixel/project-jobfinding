#!/bin/zsh
# Daily job-hunt helper for the RAG matcher.
#   scripts/jf.sh start                 start db + API (http://localhost:8000/docs)
#   scripts/jf.sh new <id>              create data/jds/<id>.md from template, then paste the JD in
#   scripts/jf.sh ingest                (re)embed all JDs (upsert, safe to rerun)
#   scripts/jf.sh match <cv.pdf> [k]    top-k JDs + LLM explanation for a CV PDF
#   scripts/jf.sh stop                  stop API and db
set -e
cd "${0:A:h}/.."
PY=.venv/bin/python
case "$1" in
  start)
    docker compose up -d db
    until docker compose exec -T db pg_isready -U postgres >/dev/null 2>&1; do sleep 1; done
    nohup .venv/bin/uvicorn app.main:app --port 8000 > /tmp/jf-api.log 2>&1 &
    echo $! > /tmp/jf-api.pid; sleep 2; curl -s localhost:8000/health; echo ;;
  new)
    f="data/jds/$2.md"; [ -e "$f" ] && { echo "exists: $f"; exit 1; }
    cat > "$f" <<T
---
id: $2
title: 
company: 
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
    [ -f "$2" ] || { echo "usage: jf.sh match <cv.pdf> [k]"; exit 1; }
    pdftotext -layout "$2" - | $PY -c 'import json,sys;print(json.dumps({"cv_text":sys.stdin.read(),"k":int(sys.argv[1])}))' "${3:-5}" \
      | curl -s localhost:8000/match/explain -H 'content-type: application/json' -d @- \
      | $PY scripts/print_match.py ;;
  stop)
    [ -f /tmp/jf-api.pid ] && kill "$(cat /tmp/jf-api.pid)" 2>/dev/null; rm -f /tmp/jf-api.pid
    docker compose stop db ;;
  *) sed -n '2,8p' "$0" ;;
esac
