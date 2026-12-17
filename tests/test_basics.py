import pytest
from fastapi.testclient import TestClient

from brain_core.api import create_app
from brain_core.config import load_config
from brain_core.jobs import Job, Scheduler
from brain_core.llm import DeviceBusy, FakeLLM, GuardedLLM, close_all, get_llm


def test_health():
    assert TestClient(create_app()).get("/health").json()["status"] == "ok"


def test_config_rejects_bad_backend(monkeypatch):
    monkeypatch.setenv("BRAIN_LLM_ENRICH", "gpu")
    with pytest.raises(SystemExit):
        load_config()


def test_fake_backend_echoes():
    assert FakeLLM().generate("ciao") == "ciao"


def test_unimplemented_backend_is_explicit(tmp_path):
    from brain_core.config import Config

    cfg = Config(tmp_path, tmp_path / "b.db", "cpu", "cpu", "127.0.0.1", 8080)
    with pytest.raises(NotImplementedError):
        get_llm("cpu", cfg)
    close_all()


def test_batch_caller_gets_device_busy_but_interactive_waits():
    g = GuardedLLM(FakeLLM("ok"))
    g._lock.acquire()
    with pytest.raises(DeviceBusy):
        g.generate("x")  # batch: yields immediately
    g._lock.release()
    assert g.generate("x") == "ok"
    assert g.generate("x", interactive=True) == "ok"


def test_scheduler_runs_due_jobs_and_survives_a_failing_one():
    t = [0.0]
    calls = []
    boom = Job("boom", 10, lambda: 1 / 0)
    ok = Job("ok", 10, lambda: calls.append(t[0]))
    s = Scheduler([boom, ok], clock=lambda: t[0])
    s.tick()
    t[0] = 5
    s.tick()  # not due yet
    t[0] = 11
    s.tick()
    assert calls == [0.0, 11]
