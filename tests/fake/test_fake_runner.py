import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest

    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "qwen38-flash-next" and not m.greedy_only
    assert m.sampling.temperature == [0.0, 2.0]
    assert m.topology("4card-bf4").cards == 4
    assert m.topology("4card-bf4").env["Q4_QUANT"] == "bf4"
    assert m.topology("4card-bf4").env["SERVE_MAX_CTX"] == "auto"
    assert m.topology("4card").cards == 4
    assert m.topology("4card").env["Q4_QUANT"] == "bf4_bf8"


def test_chat_greedy_and_sampling(runner):
    base, _ = runner
    body = {"model": "qwen38-flash-next", "messages": [{"role": "user", "content": "hi"}], "temperature": 0}
    r = httpx.post(base + "/v1/chat/completions", json=body, timeout=10)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"]
    r_smp = httpx.post(base + "/v1/chat/completions", json={**body, "temperature": 0.7}, timeout=10)
    assert r_smp.status_code == 200 and r_smp.json()["choices"][0]["message"]["content"]
    r_bad = httpx.post(base + "/v1/chat/completions", json={**body, "temperature": 3.0}, timeout=10)
    assert r_bad.status_code == 400
    assert httpx.post(base + "/tokenize", json={"messages": body["messages"]}, timeout=10).json()["count"] > 0
