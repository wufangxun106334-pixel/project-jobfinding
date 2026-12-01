"""Show API account balance(s). Keys are read from .env / the gcmp credential store
and are never printed.

Usage:
    .venv/bin/python scripts/balance.py

Notes:
    - kaiwen (gcmp.kaiwen, Anthropic-messages relay): GET https://sa.kaiwen.dev/v1/usage
      with headers x-api-key + anthropic-version. Key lives in ~/.dsh/.credentials.yaml
      under refs.KAIWEN_API_KEY. Returns {remaining, unit, today{...}, model_stats[...]}.
    - DeepSeek: GET https://api.deepseek.com/user/balance (Bearer DEEPSEEK_API_KEY)
    - SiliconFlow: GET /v1/user/info is deprecated (code 20092, data=null), so it is
      skipped on purpose. bge-m3 embeddings on SiliconFlow are free-tier anyway.
"""
import json
import re
import urllib.request
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
CRED_FILE = Path.home() / ".dsh" / ".credentials.yaml"
KAIWEN_BASE = "https://sa.kaiwen.dev"
SYMBOL = {"CNY": "¥", "USD": "$"}


def env(key: str) -> str:
    """Read KEY=value from .env without touching os.environ."""
    if not ENV_FILE.exists():
        return ""
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def get_json(url: str, token: str) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def cred(name: str) -> str:
    """Read a secret ref from the gcmp / dsh credential store (never printed)."""
    if not CRED_FILE.exists():
        return ""
    m = re.search(rf"^\s*{name}:\s*(\S+)\s*$", CRED_FILE.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


def kaiwen() -> str:
    key = cred("KAIWEN_API_KEY")
    if not key:
        return "kaiwen: 未配置 key"
    try:
        req = urllib.request.Request(
            f"{KAIWEN_BASE}/v1/usage",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read())
    except Exception as e:  # network / auth failures must not break the caller
        return f"kaiwen: 查询失败 ({e})"
    unit = d.get("unit", "USD")
    bal = d.get("remaining", d.get("balance", "?"))
    return f"kaiwen {SYMBOL.get(unit, unit + ' ')}{bal}"


def deepseek() -> str:
    key = env("DEEPSEEK_API_KEY")
    if not key:
        return "DeepSeek: 未配置 key"
    try:
        d = get_json("https://api.deepseek.com/user/balance", key)
    except Exception as e:  # network / auth failures must not break the caller
        return f"DeepSeek: 查询失败 ({e})"
    b = (d.get("balance_infos") or [{}])[0]
    cur = b.get("currency", "CNY")
    return f"DeepSeek {SYMBOL.get(cur, cur + ' ')}{b.get('total_balance', '?')}"


if __name__ == "__main__":
    print("余额 | " + " | ".join(filter(None, [kaiwen(), deepseek()])))
