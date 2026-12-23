"""The single-GPU-call agent path (LLM_BACKEND=zerogpu), exercised with a fake GPU backend that
runs the real core.draft_loop, so no model download or GPU is needed."""
import os
import pickle
import time

import pytest

GOOD = "The main drivers are Credit Bureau Score 2 and Loan Term (Months)."
BAD = "The applicant is a woman, which matters here."  # breaks the protected-attribute rule


class FakeGPU:
    """Stands in for zerogpu.ZeroGPULLM: one call runs the whole draft/guardrail/retry loop."""
    single_call = True

    def __init__(self, core, outputs=(), delay_s=0.0, call_delay_s=0.0, error=None):
        self.core, self.outputs, self.delay_s = core, list(outputs), delay_s
        self.call_delay_s, self.error = call_delay_s, error
        self.calls, self.generations, self.args, self.result = 0, 0, None, None

    def _generate(self, prompt, max_time_s, temperature):
        self.generations += 1
        time.sleep(self.delay_s)
        return self.outputs.pop(0)

    def draft_with_retry(self, *args):
        self.calls += 1
        self.args = args
        time.sleep(self.call_delay_s)
        if self.error:
            raise self.error
        self.result = self.core.draft_loop(self._generate, *args)
        return self.result


@pytest.fixture
def gpu(core, monkeypatch):
    def install(**kw):
        fake = FakeGPU(core, **kw)
        monkeypatch.setattr(core, "llm", fake)
        return fake
    return install


def test_retry_happens_inside_one_gpu_call(core, applicant, gpu):
    fake = gpu(outputs=[BAD, GOOD])
    r = core.ask(applicant, "Why?")
    assert fake.calls == 1 and fake.generations == 2
    assert r["llm_used"] and r["llm_attempts"] == 2
    assert [d["violation"] for d in r["drafts"]] == ["cites a protected attribute", None]


def test_at_most_one_retry(core, applicant, gpu):
    fake = gpu(outputs=[BAD, BAD, GOOD])
    r = core.ask(applicant, "Why?")
    assert fake.generations == 2 and not r["llm_used"]
    assert r["guardrail_rejection"] == "cites a protected attribute"


def test_retry_skipped_when_it_would_not_fit(core, applicant, gpu, monkeypatch):
    monkeypatch.setattr(core, "LLM_TIME_LIMIT_S", 1.0)
    fake = gpu(outputs=[BAD, GOOD], delay_s=0.4)  # 1.0 - 0.4 - 0.3 margin < 0.4 * 1.2 needed
    r = core.ask(applicant, "Why?")
    assert fake.generations == 1 and r["retry_skipped"] and not r["llm_used"]


def test_timeout_returns_fixed_text(core, applicant, gpu, monkeypatch):
    monkeypatch.setattr(core, "LLM_TIME_LIMIT_S", 0.5)
    gpu(outputs=[GOOD], call_delay_s=2.0)  # e.g. waiting in the GPU queue
    t = time.time()
    r = core.ask(applicant, "Why?")
    assert time.time() - t < 1.8
    assert not r["llm_used"] and r["llm_error"] == "timed out after 0.5 s"
    assert r["answer"].startswith(f"FINAL ANSWER: {r['decision']}")


@pytest.mark.parametrize("error,expected", [
    (Exception("You have exceeded your GPU quota (20s requested vs. 5s left)."), "GPU quota exceeded"),
    (RuntimeError("CUDA error: device-side assert triggered"), "LLM error (RuntimeError)"),
])
def test_quota_and_gpu_errors_return_fixed_text(core, applicant, gpu, error, expected):
    gpu(error=error)
    r = core.ask(applicant, "Why?")
    assert not r["llm_used"] and r["llm_error"] == expected
    assert r["answer"].startswith(f"FINAL ANSWER: {r['decision']}")


def test_gpu_call_takes_and_returns_picklable_data(core, applicant, gpu):
    fake = gpu(outputs=[GOOD])
    core.ask(applicant, "Why?")
    base, decision, facts, max_retries, started_at, limit_s = fake.args
    assert isinstance(base, str) and isinstance(decision, str) and isinstance(facts, dict)
    pickle.loads(pickle.dumps(fake.args))
    pickle.loads(pickle.dumps(fake.result))


def test_events_reach_the_stream(core, applicant, gpu):
    gpu(outputs=[BAD, GOOD])
    states = list(core.ask_stream(applicant, "Why?"))
    after_draft = [s for s in states if s["draft_log"]]
    assert after_draft and len(after_draft[0]["draft_log"]) == 2  # both drafts in one step
    assert states[-1]["llm_used"]


def test_retrieved_policy_stays_in_the_prompt(core, applicant, gpu):
    fake = gpu(outputs=[GOOD])
    core.ask(applicant, "Is the applicant eligible under our credit policy?")
    assert "RETRIEVED POLICY" in fake.args[0] and "CREDIT POLICY" in fake.args[0]


def test_zerogpu_defaults():
    from tests.conftest import ROOT
    src = (ROOT / "api" / "zerogpu.py").read_text(encoding="utf-8")
    assert '"ZEROGPU_MAX_NEW_TOKENS", "60"' in src and "@spaces.GPU(duration=GPU_DURATION_S)" in src
    assert '"Qwen/Qwen2.5-7B-Instruct"' in src


@pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="downloads an embedding model; set RUN_MODEL_TESTS=1")
def test_cpu_embeddings_retrieve_the_right_policy_section(core):
    pytest.importorskip("sentence_transformers")
    emb = core._cpu_embeddings(core.EMBED_CPU, query_prefix=core.EMBED_CPU_QUERY_PREFIX)
    retriever = core.build_retriever(emb)
    hits = retriever.invoke("What is the maximum loan term for the portfolio?")
    assert hits[0].metadata["section"] == "portfolio"
    hits = retriever.invoke("Which risk level needs a manual review?")
    assert any(h.metadata["section"] == "risk_scoring" for h in hits)
