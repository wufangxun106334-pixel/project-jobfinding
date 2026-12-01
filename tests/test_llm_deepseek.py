"""DeepSeek path with a mocked OpenAI client: checks single-round JSON, prefix caching, and validation retry."""
import json
from datetime import date

from openai.types.chat import ChatCompletion

from app import llm
from app.config import Settings
from app.schemas import JobMatch


def _completion(content: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-chat",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        }
    )


class FakeOpenAI:
    def __init__(self, replies: list[ChatCompletion]):
        self.calls: list[dict] = []
        self._replies = list(replies)
        outer = self

        class _Completions:
            def create(self, **kw):
                outer.calls.append(kw)
                return outer._replies.pop(0)

        self.chat = type("Chat", (), {"completions": _Completions()})()


def test_extract_json():
    assert llm.extract_json('blah ```json\n{"a": 1}\n``` tail') == '{"a": 1}'
    assert llm.extract_json('Sure! {"a": {"b": 2}} done') == '{"a": {"b": 2}}'


def test_deepseek_full_jd_json_object_and_retry(monkeypatch):
    bad_reply = _completion('{"explanations": [{"job_id": "j1"}]}')
    good_reply = _completion(
        "Here you go:\n```json\n"
        + json.dumps(
            {
                "explanations": [
                    {
                        "job_id": "j1",
                        "fit_score": 82,
                        "apply_verdict": "Strong Apply",
                        "hard_blockers": [],
                        "visa_sponsorship": "yes",
                        "visa_quote": "Visa sponsorship is provided.",
                        "matched_skills": ["Python"],
                        "ats_keyword_gaps": ["FastAPI"],
                        "missing_skills": ["Go"],
                        "reason": "Strong Python overlap with the full JD.",
                        "deadline": "2027-01-31",
                        "expired": False,
                    }
                ]
            }
        )
        + "\n```"
    )
    fake = FakeOpenAI([bad_reply, good_reply])
    monkeypatch.setattr("openai.OpenAI", lambda **kw: fake)

    m = JobMatch(
        job_id="j1",
        title="Backend Dev",
        company="Acme",
        deadline=date(2027, 1, 31),
        score=0.9,
        evidence=["short snippet"],
        body="Full JD text: Python and Go required. Visa sponsorship is provided.",
    )
    out = llm.explain("Python developer CV text", [m], Settings(llm_provider="deepseek"))
    _, reconciled = llm.reconcile_and_sort([m], out)

    assert len(fake.calls) == 2
    assert fake.calls[0]["response_format"] == {"type": "json_object"}
    assert "tools" not in fake.calls[0]
    user_prompt = fake.calls[0]["messages"][1]["content"]
    assert user_prompt.startswith("<cv>\nPython developer CV text\n</cv>")
    assert "Full JD text: Python and Go required." in user_prompt

    assert reconciled[0].fit_score == 82
    assert reconciled[0].apply_verdict == "Strong Apply"
    assert reconciled[0].visa_sponsorship == "yes"
    assert reconciled[0].deadline == "2027-01-31"
