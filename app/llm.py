"""RAG generation step: CV + retrieved JD chunks -> LLM -> structured JSON.

- Provider switch: LLM_PROVIDER=deepseek (default) | anthropic | bedrock | fake
- Tool calling: manual tool-use loop with get_deadline
- Structured output:
    anthropic/bedrock -> output_config.format json_schema (constrained decoding)
    deepseek          -> schema in prompt + JSON extraction (no strict schema support)
  Both are validated with Pydantic; 1 retry with the validation error fed back.
"""
import json
import logging
import re

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.schemas import ExplanationList, JobMatch, MatchExplanation
from app.tools import TOOLS, get_deadline, run_tool

log = logging.getLogger(__name__)
MAX_TOOL_ROUNDS = 6

SYSTEM_PROMPT = """You are a graduate careers advisor who explains how well a candidate's CV fits specific jobs.

Rules:
- Base every claim only on the CV and the JD excerpts provided. If a requirement is not in the excerpts, do not invent it.
- For every job, call get_deadline with its job_id before answering, and copy the returned deadline and expired flag.
- fit_score is 0-100: 80+ = meets nearly all core requirements; 50-79 = meets several, has clear gaps; below 50 = weak fit.
- matched_skills / missing_skills: short skill names (e.g. "Python", "Docker"), max 8 each.
- reason: 2-3 sentences, concrete, referencing the JD.
- Return one explanation per job, in the order given."""


class LLMRefusal(RuntimeError):
    pass


def _context(cv_text: str, matches: list[JobMatch]) -> str:
    parts = [f"<cv>\n{cv_text}\n</cv>\n"]
    for m in matches:
        ev = "\n...\n".join(m.evidence)
        parts.append(f'<job job_id="{m.job_id}" title="{m.title}" company="{m.company}">\n{ev}\n</job>')
    return "\n".join(parts)


def _schema() -> dict:
    return ExplanationList.model_json_schema()


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> str:
    """Pull a JSON object out of free text (handles ```json fences and leading prose)."""
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


def explain(cv_text: str, matches: list[JobMatch], settings: Settings | None = None) -> list[MatchExplanation]:
    s = settings or get_settings()
    if not matches:
        return []
    if s.llm_provider == "fake":
        return fake_explain(cv_text, matches)
    if s.llm_provider == "deepseek":
        return _explain_openai_compat(cv_text, matches, s)
    return _explain_anthropic(cv_text, matches, s)


# ---------------- DeepSeek (OpenAI-compatible chat completions) ----------------
def _openai_tools() -> list[dict]:
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["description"],
                          "parameters": t["input_schema"]}} for t in TOOLS]


def _explain_openai_compat(cv_text: str, matches: list[JobMatch], s: Settings) -> list[MatchExplanation]:
    from openai import OpenAI

    client = OpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    system = (SYSTEM_PROMPT + "\n\nAfter all tool calls, reply with ONLY a JSON object (no prose) "
              "matching this JSON schema:\n" + json.dumps(_schema()))
    messages: list = [{"role": "system", "content": system},
                      {"role": "user", "content": _context(cv_text, matches)}]
    last_err: Exception | None = None
    for attempt in range(2):
        for _ in range(MAX_TOOL_ROUNDS):
            resp = client.chat.completions.create(
                model=s.deepseek_model, messages=messages, tools=_openai_tools(), temperature=0.2)
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    try:
                        out, _ = run_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))
                    except json.JSONDecodeError as e:
                        out = json.dumps({"error": f"invalid JSON arguments: {e}"})
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
                continue
            break
        else:
            raise RuntimeError("tool loop exceeded MAX_TOOL_ROUNDS")

        try:
            return ExplanationList.model_validate_json(extract_json(msg.content or "")).explanations
        except ValidationError as e:
            last_err = e
            log.warning("invalid JSON from model (attempt %d): %s", attempt + 1, e)
            messages.append({"role": "user",
                             "content": f"Your JSON failed validation: {e}. Return corrected JSON only."})
    raise RuntimeError(f"model output failed validation twice: {last_err}")


# ---------------- Claude (Anthropic API / AWS Bedrock) ----------------
def _anthropic_client(s: Settings):
    import anthropic

    if s.llm_provider == "bedrock":
        return anthropic.AnthropicBedrockMantle(aws_region=s.aws_region), s.bedrock_model
    return anthropic.Anthropic(), s.anthropic_model


def _explain_anthropic(cv_text: str, matches: list[JobMatch], s: Settings) -> list[MatchExplanation]:
    client, model = _anthropic_client(s)
    extra: dict = {}
    if s.llm_provider == "anthropic":
        # Server-side refusal fallback (not available on Bedrock).
        extra = {"extra_headers": {"anthropic-beta": "server-side-fallback-2026-07-01"},
                 "extra_body": {"fallbacks": "default"}}

    messages: list = [{"role": "user", "content": _context(cv_text, matches)}]
    last_err: Exception | None = None
    for attempt in range(2):  # 1 retry on invalid JSON
        for _ in range(MAX_TOOL_ROUNDS):
            resp = client.messages.create(
                model=model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
                output_config={"effort": "medium",
                               "format": {"type": "json_schema", "schema": _schema()}},
                **extra,
            )
            if resp.stop_reason == "refusal":
                raise LLMRefusal(str(getattr(resp, "stop_details", "")))
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "tool_use":
                results = []
                for b in resp.content:
                    if b.type == "tool_use":
                        out, is_err = run_tool(b.name, b.input)
                        results.append({"type": "tool_result", "tool_use_id": b.id,
                                        "content": out, "is_error": is_err})
                messages.append({"role": "user", "content": results})  # all results in ONE message
                continue
            break
        else:
            raise RuntimeError("tool loop exceeded MAX_TOOL_ROUNDS")

        text = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            return ExplanationList.model_validate_json(text).explanations
        except ValidationError as e:
            last_err = e
            log.warning("invalid JSON from model (attempt %d): %s", attempt + 1, e)
            messages.append({"role": "user",
                             "content": f"Your JSON failed validation: {e}. Return corrected JSON only."})
    raise RuntimeError(f"model output failed validation twice: {last_err}")


# ---------- deterministic stand-in for tests / CI (no API calls) ----------
_SKILL = re.compile(r"\b(python|sql|java|javascript|typescript|react|docker|kubernetes|aws|azure|gcp|"
                    r"pytorch|tensorflow|scikit-learn|pandas|spark|fastapi|django|terraform|linux|"
                    r"git|ci/cd|nlp|llm|tableau|power bi|excel|go|c\+\+|statistics|machine learning)\b", re.I)


def _skills(text: str) -> set[str]:
    return {m.lower() for m in _SKILL.findall(text)}


def fake_explain(cv_text: str, matches: list[JobMatch]) -> list[MatchExplanation]:
    cv = _skills(cv_text)
    out = []
    for m in matches:
        jd = _skills(" ".join(m.evidence))
        hit, miss = sorted(cv & jd), sorted(jd - cv)
        score = round(100 * len(hit) / len(jd)) if jd else 50
        dl = get_deadline(m.job_id)
        out.append(MatchExplanation(
            job_id=m.job_id, fit_score=score, matched_skills=hit[:8], missing_skills=miss[:8],
            reason=f"[fake] CV covers {len(hit)} of {len(jd)} skills found in the JD excerpts.",
            deadline=dl.get("deadline"), expired=bool(dl.get("expired")),
        ))
    return out


if __name__ == "__main__":  # quick manual check
    print(json.dumps(_schema(), indent=2))
