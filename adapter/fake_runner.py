"""Fake runner for MOATGATE_FAKE=1: serves greedy chat + /tokenize for Qwen3.8-Flash-Next without cards."""

import os

from fastapi import Request
from fastapi.responses import JSONResponse
from moatgate_runner import Runner
from moatgate_runner.fakes import build_chat, fake_load


def main() -> None:
    names = os.environ.get("MOATGATE_MODEL_NAMES", "qwen38-flash-next").split(",")
    r = Runner("qwen38-flash-next", close_marker="qwen38-flash-next: mesh closed (fake)")

    @r.app.middleware("http")
    async def check_sampling(request: Request, call_next):
        if request.url.path == "/v1/chat/completions":
            body = await request.json()
            temp = float(body.get("temperature", 0))
            if not (0.0 <= temp <= 2.0):
                return JSONResponse(
                    {"error": {"message": "temperature must be between 0 and 2",
                               "type": "invalid_request_error", "param": "temperature"}},
                    status_code=400,
                )
        return await call_next(request)

    build_chat(r, names)
    topo = os.environ.get("MOATGATE_TOPOLOGY", "4card-bf4")
    r.on_close(lambda: r.log(f"closing qwen38-flash-next ({topo})"))
    r.run(lambda rr: fake_load(rr, open_s=0.8, load_s=2.0, warm_s=1.0, cache_s=2.5))


if __name__ == "__main__":
    main()
