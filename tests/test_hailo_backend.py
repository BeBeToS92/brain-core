"""The Hailo backend against a stand-in for hailo_platform: checks call shape and lifecycle only.

This does NOT prove it works on a real Hailo-10H. `brain llm probe` on the Pi does that.
"""
import sys
import types

import pytest

from brain_core.llm.hailo import HailoLLM, build_messages, clean_output, probe


class FakeVDevice:
    created = 0

    def __init__(self, params=None):
        FakeVDevice.created += 1
        self.released = False

    @staticmethod
    def create_params():
        return object()

    def release(self):
        self.released = True


class FakeGenAI:
    last = None

    def __init__(self, vdevice, hef):
        FakeGenAI.last = self
        self.cleared = 0
        self.seen = None

    def generate_all(self, prompt, temperature=0.1, seed=0, max_generated_tokens=100):
        self.seen = {"prompt": prompt, "temperature": temperature, "max": max_generated_tokens}
        return "Ciao mondo.<|im_end|>"

    def generate(self, prompt, temperature=0.1, seed=0, max_generated_tokens=100):
        class Ctx:
            def __enter__(s):
                return iter(["Ciao", " mondo", "<|im_end|>"])

            def __exit__(s, *a):
                return False

        return Ctx()

    def clear_context(self):
        self.cleared += 1

    def release(self):
        pass


@pytest.fixture
def hailo_modules(monkeypatch, tmp_path):
    plat = types.ModuleType("hailo_platform")
    plat.VDevice = FakeVDevice
    genai = types.ModuleType("hailo_platform.genai")
    genai.LLM = FakeGenAI
    monkeypatch.setitem(sys.modules, "hailo_platform", plat)
    monkeypatch.setitem(sys.modules, "hailo_platform.genai", genai)
    FakeVDevice.created = 0
    hef = tmp_path / "model.hef"
    hef.write_bytes(b"x")
    return hef


def test_messages_use_hailo_chat_format():
    msgs = build_messages("user text", "sys text")
    assert msgs[0] == {"role": "system", "content": [{"type": "text", "text": "sys text"}]}
    assert msgs[1]["role"] == "user"


def test_generate_opens_once_clears_context_and_strips_special_tokens(hailo_modules):
    llm = HailoLLM(hailo_modules)
    assert llm.generate("a", system="s", max_tokens=77) == "Ciao mondo."
    assert llm.generate("b") == "Ciao mondo."
    assert FakeVDevice.created == 1  # session opened once
    assert FakeGenAI.last.cleared == 2  # no context leaks between notes
    assert FakeGenAI.last.seen["max"] == 77 or FakeGenAI.last.seen["max"] == 512


def test_stream_yields_clean_pieces(hailo_modules):
    assert list(HailoLLM(hailo_modules).stream("a")) == ["Ciao", " mondo"]


def test_unknown_kwargs_are_dropped_for_older_runtimes(hailo_modules, monkeypatch):
    class Old(FakeGenAI):
        def generate_all(self, prompt, temperature=0.1):  # no seed, no max tokens
            return "ok"

    sys.modules["hailo_platform.genai"].LLM = Old
    assert HailoLLM(hailo_modules).generate("a", max_tokens=10) == "ok"


def test_missing_hef_and_missing_runtime_are_clear_errors(tmp_path):
    with pytest.raises(SystemExit):
        HailoLLM(None)
    with pytest.raises(SystemExit):
        HailoLLM(tmp_path / "nope.hef").open()


def test_close_releases(hailo_modules):
    llm = HailoLLM(hailo_modules)
    llm.generate("a")
    vd = llm._vdevice
    llm.close()
    assert vd.released and llm._llm is None


def test_probe_reports_ttft(hailo_modules):
    out = probe(HailoLLM(hailo_modules), runs=3)
    assert out["runs"] == 3 and out["ttft_median_s"] >= 0


def test_clean_output():
    assert clean_output(" <|im_start|>hi<|im_end|> ") == "hi"
