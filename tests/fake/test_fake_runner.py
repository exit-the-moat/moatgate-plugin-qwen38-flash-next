import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest

    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "qwen38-flash-next" and m.greedy_only
    assert m.sampling.temperature == [0.0, 0.0]
    assert m.topology("4card-bf4").cards == 4
    assert m.topology("4card-bf4").env["Q4_QUANT"] == "bf4"
    assert m.topology("4card-bf4").env["SERVE_MAX_CTX"] == "auto"
    assert m.topology("4card").cards == 4
    assert m.topology("4card").env["Q4_QUANT"] == "bf4_bf8"


def test_chat_greedy_and_tokenize(runner):
    base, _ = runner
    body = {"model": "qwen38-flash-next", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    r = httpx.post(base + "/v1/chat/completions", json=body, timeout=10)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"]
    r_bad = httpx.post(base + "/v1/chat/completions", json={**body, "temperature": 0.7}, timeout=10)
    assert r_bad.status_code == 400 and "greedy" in r_bad.json()["error"]["message"]
    # H2-04: bool temperature, bad max_tokens, non-dict body, non-dict messages return 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "temperature": False}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "max_tokens": "abc"}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "max_tokens": 0}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "max_tokens": True}, timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json=[], timeout=10).status_code == 400
    assert httpx.post(base + "/v1/chat/completions", json={**body, "messages": ["bad"]}, timeout=10).status_code == 400
    assert httpx.post(base + "/tokenize", json=[], timeout=10).status_code == 400
    assert httpx.post(base + "/tokenize", json={"messages": ["bad"]}, timeout=10).status_code == 400
    assert httpx.post(base + "/tokenize", json={"messages": body["messages"]}, timeout=10).json()["count"] > 0


def test_h2_04_serve_adaptive_input_validation(monkeypatch):
    """Direct unit test of adapter/serve_adaptive.py OpenAIAdaptiveHandler.do_POST validation."""
    import importlib.util
    import io
    import json
    import sys
    import types
    from pathlib import Path

    # Stub Blackhole-only modules so serve_adaptive can be imported without TT hardware
    stub_prof = types.ModuleType("fl_unified_profile")
    stub_prof.apply_q38_tp4_env = lambda **kwargs: None
    stub_eng = types.ModuleType("fl_adaptive_engine")
    stub_eng.AdaptiveStream = object
    stub_eng.Qwen38AdaptiveEngine = object
    stub_tok = types.ModuleType("tokenizers")
    stub_tok.Tokenizer = object

    monkeypatch.setitem(sys.modules, "fl_unified_profile", stub_prof)
    monkeypatch.setitem(sys.modules, "fl_adaptive_engine", stub_eng)
    monkeypatch.setitem(sys.modules, "tokenizers", stub_tok)

    adapter_path = Path(__file__).resolve().parents[2] / "adapter" / "serve_adaptive.py"
    spec = importlib.util.spec_from_file_location("serve_adaptive_test_mod", adapter_path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "serve_adaptive_test_mod", mod)
    spec.loader.exec_module(mod)

    class _FakeTok:
        def encode(self, text):
            return types.SimpleNamespace(ids=list(range(max(1, len(text.split())))))

    class _FakeBridge:
        ready = True
        tok = _FakeTok()

        def submit_generate(self, prompt_ids, max_tokens=2048, stop=None):
            yield ("ok", "stop", {"prompt_tokens": len(prompt_ids), "completion_tokens": 1, "total_tokens": len(prompt_ids) + 1})

    monkeypatch.setattr(mod, "BRIDGE", _FakeBridge())

    def _call_post(path: str, raw_body: bytes) -> tuple[int, dict]:
        h = mod.OpenAIAdaptiveHandler.__new__(mod.OpenAIAdaptiveHandler)
        h.path = path
        h.headers = {"Content-Length": str(len(raw_body))}
        h.rfile = io.BytesIO(raw_body)
        resp: dict = {}

        def _capture(code: int, obj):
            resp["code"] = code
            resp["body"] = obj

        h._send_json = _capture
        h.do_POST()
        return resp["code"], resp["body"]

    # Non-dict JSON payloads -> 400
    for ep in ("/v1/chat/completions", "/v1/completions", "/tokenize"):
        code, _ = _call_post(ep, b"[]")
        assert code == 400, (ep, code)

    # Bool & non-finite temperature -> 400
    valid_msg = [{"role": "user", "content": "hello"}]
    for bad_raw in (
        json.dumps({"messages": valid_msg, "temperature": False}).encode(),
        json.dumps({"messages": valid_msg, "temperature": True}).encode(),
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}',
        json.dumps({"messages": valid_msg, "temperature": 0.5}).encode(),
    ):
        code, _ = _call_post("/v1/chat/completions", bad_raw)
        assert code == 400, (bad_raw, code)

    # Invalid max_tokens -> 400
    for bad_mt in ("abc", 0, -5, True, False, 1.5):
        code, _ = _call_post("/v1/chat/completions", json.dumps({"messages": valid_msg, "max_tokens": bad_mt}).encode())
        assert code == 400, (bad_mt, code)

    # Non-dict message elements -> 400 in both chat and /tokenize
    for ep in ("/v1/chat/completions", "/tokenize"):
        code, _ = _call_post(ep, json.dumps({"messages": ["not-a-dict"]}).encode())
        assert code == 400, (ep, code)

    # Valid requests still succeed with 200
    code, body = _call_post("/tokenize", json.dumps({"messages": valid_msg}).encode())
    assert code == 200 and body["count"] > 0
    code, body = _call_post("/v1/chat/completions", json.dumps({"messages": valid_msg, "temperature": 0, "max_tokens": 16}).encode())
    assert code == 200 and body["choices"][0]["message"]["content"] == "ok"
