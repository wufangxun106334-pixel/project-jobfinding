"""DeepSeek path with a mocked OpenAI client: checks the tool loop plumbing and JSON parsing."""
import json

from openai.types.chat import ChatCompletion

from app import llm
from app.config import Settings
from app.schemas import JobMatch


def _completion(message: dict) -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "deepseek-chat",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
    })


class FakeOpenAI:
    def __init__(self, **_):
        self.calls: list[list] = []
        replies = [
            _completion({"content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_deadline", "arguments": json.dumps({"job_id": "j1"})}}]}),
            _completion({"content": "Here you go:\n```json\n" + json.dumps({"explanations": [{
                "job_id": "j1", "fit_score": 72, "matched_skills": ["Python"], "missing_skills": ["Go"],
                "reason": "Good overlap.", "deadline": "2027-01-31", "expired": False}]}) + "\n```"}),
        ]
        outer = self

        class _Completions:
            def create(self, **kw):
                outer.calls.append(list(kw["messages"]))
                return replies.pop(0)

        self.chat = type("Chat", (), {"completions": _Completions()})()


def test_extract_json():
    assert llm.extract_json('blah ```json\n{"a": 1}\n``` tail') == '{"a": 1}'
    assert llm.extract_json('Sure! {"a": {"b": 2}} done') == '{"a": {"b": 2}}'


def test_deepseek_tool_loop(monkeypatch):
    fake = FakeOpenAI()
    monkeypatch.setattr("openai.OpenAI", lambda **kw: fake)
    monkeypatch.setattr(llm, "run_tool", lambda name, args: (json.dumps({"job_id": args["job_id"],
                        "deadline": "2027-01-31", "expired": False}), False))
    m = JobMatch(job_id="j1", title="T", company="C", score=0.9, evidence=["Python Go"])
    out = llm.explain("Python developer CV text", [m], Settings(llm_provider="deepseek"))

    assert out[0].fit_score == 72 and out[0].deadline == "2027-01-31"
    second_call = fake.calls[1]
    assert second_call[-1]["role"] == "tool" and second_call[-1]["tool_call_id"] == "call_1"
    assert second_call[-2]["tool_calls"][0]["function"]["name"] == "get_deadline"
