# SPDX-License-Identifier: Apache-2.0
"""Moatgate Adaptive Continuous-Batching OpenAI HTTP/SSE Server for Qwen3.8-Flash-Next (4x p150a).

Backed by `fl_adaptive_engine.py` (`FLASH_CODE_DIR`, `q38/unified-best` + `fl_unified_profile.py`):
  - Shared 1M-token blk4 paged KV pool (`Blk4PageManager`) + Lightning Indexer enabled at ALL depths.
  - 4-card Phase-4 Turbo Prefill (`TPPrefillB`) capturing KV + GDN + PLE + 256-tok DFlash2 draft taps.
  - Adaptive Decode Mode Switcher (ZERO KV page migration, ZERO re-prefill, 0 leaked pages):
      * Active streams B <= MOATGATE_DF2_MAX_B (default 4; configurable up to 8/16):
        Unified MT / B4 Sparse DFlash2 (R=8, Batched BF8+HiFi2 Drafter).
      * Active streams B > MOATGATE_DF2_MAX_B (up to MOATGATE_PLAIN_MAX_B, default 32):
        Optimized Sparse Plain (R=1, Single-Wave QSA, Coalesced H2D, Fused HC2_M32_AG4).

Side-by-side opt-in adapter (leaves existing `adapter/serve_openai.py` and `serve.sh` untouched).
"""
from __future__ import annotations

import json
import math
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

for _p in (
    os.environ.get("FLASH_CODE_DIR", ""),
    os.environ.get("FLASH_WORK_DIR", ""),
    "/w/model",
    "/w",
):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

# Apply certified Qwen3.8 4-card Unified Best profile BEFORE importing flash_tp/ttnn!
import fl_unified_profile  # noqa: E402

fl_unified_profile.apply_q38_tp4_env(enable_df2=True, override=False)

from tokenizers import Tokenizer  # noqa: E402
from fl_adaptive_engine import AdaptiveStream, Qwen38AdaptiveEngine  # noqa: E402

MODEL_ID = os.environ.get("SERVE_MODEL_ID", "qwen38-flash-next")
HOST = os.environ.get("SERVE_HOST", "127.0.0.1")
PORT = int(os.environ.get("SERVE_PORT", "8091"))
SERVE_MAX_CTX_RAW = os.environ.get("SERVE_MAX_CTX", "auto").strip().lower()
DRAM_HEADROOM_GB = float(os.environ.get("SERVE_DRAM_HEADROOM_GB", "3.2"))
MAX_CTX_CAP = int(os.environ.get("SERVE_MAX_CTX_CAP", "1310720"))
DF2_MAX_B = int(os.environ.get("MOATGATE_DF2_MAX_B", "4"))
PLAIN_MAX_B = int(os.environ.get("MOATGATE_PLAIN_MAX_B", "32"))
DF2_MAXC = int(os.environ.get("DF2_MAXC", "768"))
SEED_TAIL_N = int(os.environ.get("DF2_SEED_TAIL", "256"))
TOK_PATH = os.environ.get(
    "SERVE_TOK_PATH",
    os.path.join(os.environ.get("FLASH_MODEL", "/models/qwen4"), "tokenizer.json"),
)


def log(msg: str) -> None:
    print(f"[serve_adaptive {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def render_content(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for item in c:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "text" in item:
                    parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return "" if c is None else str(c)


def _render_tools(tools: list) -> str:
    lines = [
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
    ]
    for tool in tools:
        if not isinstance(tool, dict):
            lines.append(json.dumps(tool, ensure_ascii=False))
        elif tool.get("type") == "function" and "function" in tool:
            lines.append(json.dumps(tool, ensure_ascii=False))
        elif "function" in tool:
            lines.append(json.dumps({"type": "function", "function": tool["function"]}, ensure_ascii=False))
        else:
            lines.append(json.dumps({"type": "function", "function": tool}, ensure_ascii=False))
    lines.append(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return "\n".join(lines)


def _render_tool_calls(tool_calls: list) -> str:
    parts = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", ""))
        args = fn.get("arguments")
        if isinstance(args, str) and args.strip():
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
            except json.JSONDecodeError:
                pass
        chunks = [f"<tool_call>\n<function={name}>\n"]
        if isinstance(args, dict):
            for k, v in args.items():
                v_s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                chunks.append(f"<parameter={k}>\n{v_s}\n</parameter>\n")
        chunks.append("</function>\n</tool_call>")
        parts.append("".join(chunks))
    return "".join(parts)


def format_chat_prompt(
    messages,
    enable_thinking: bool = False,
    tools=None,
    reasoning_effort=None,
    preserve_thinking: bool = True,
) -> str:
    re_s = str(reasoning_effort).strip().lower() if reasoning_effort is not None else None
    if re_s in ("xhigh", "high", "low", "off"):
        effort = re_s if enable_thinking or re_s == "off" else "off"
    else:
        effort = "high" if enable_thinking else "off"

    out = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        out.append(f"\n\n{_render_tools(tools)}")
    out.append("<|im_end|>\n")

    last_user = -1
    if not preserve_thinking:
        for i, msg in enumerate(messages):
            if str(msg.get("role", "")).strip() == "user":
                last_user = i

    for i, msg in enumerate(messages):
        raw_role = str(msg.get("role", "user")).strip()
        role = "system" if raw_role == "developer" else raw_role
        content = render_content(msg.get("content", ""))
        if role in ("system", "user"):
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning = ""
            if preserve_thinking or i >= last_user:
                r_raw = msg.get("reasoning_content") if "reasoning_content" in msg else msg.get("reasoning", "")
                reasoning = render_content(r_raw).strip()
            out.append("<|im_start|>assistant\n<think>")
            if effort == "off" and not reasoning:
                out.append("</think>")
            else:
                out.append(f"{reasoning}</think>")
            out.append(content.strip())
            if msg.get("tool_calls"):
                out.append(_render_tool_calls(msg["tool_calls"]))
            out.append("<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    out.append("<|im_start|>assistant\n")
    if not enable_thinking:
        out.append("<think>\n\n</think>\n\n")
    return "".join(out)


def _decode_gen_tokens(tok: Tokenizer, ids: List[int]) -> str:
    if not ids:
        return ""
    return tok.decode(ids, skip_special_tokens=False)


@dataclass
class _ClientReq:
    req_id: int
    prompt_ids: List[int]
    max_tokens: int
    stop_list: List[str]
    out_q: queue.Queue
    cancel_ev: threading.Event
    t_submit: float = field(default_factory=time.perf_counter)
    prev_text: str = ""
    strm: Optional[AdaptiveStream] = None


class AdaptiveServingBridge:
    """Continuous-batching multi-stream scheduler bridging ThreadingHTTPServer <-> Qwen38AdaptiveEngine."""

    def __init__(self) -> None:
        self._pending_q: queue.Queue = queue.Queue()
        self._stop_ev = threading.Event()
        self._req_counter = 0
        self._req_lock = threading.Lock()
        self._active_reqs: Dict[int, _ClientReq] = {}

        self.tok = Tokenizer.from_file(TOK_PATH)
        self.eos_ids = {
            x for x in (
                self.tok.token_to_id("<|im_end|>"),
                self.tok.token_to_id("<|endoftext|>"),
                248044,
                248046,
            ) if x is not None
        }

        req_ctx = "auto" if SERVE_MAX_CTX_RAW in ("", "auto", "0") else int(SERVE_MAX_CTX_RAW)
        self.engine = Qwen38AdaptiveEngine(
            df2_max_b=DF2_MAX_B,
            plain_max_b=PLAIN_MAX_B,
            max_ctx=req_ctx,
            max_ctx_cap=MAX_CTX_CAP,
            headroom_gb=DRAM_HEADROOM_GB,
            df2_maxc=DF2_MAXC,
            seed_tail_n=SEED_TAIL_N,
            apply_profile=False,  # already applied above
            log_fn=log,
        )
        self.engine.eos_ids.update(self.eos_ids)
        self.ready = True
        log(
            f"READY in {self.engine.load_s}s | engine=q38_adaptive | "
            f"DF2(B<={DF2_MAX_B}) / Plain(B<={PLAIN_MAX_B}) | MAX_CTX={self.engine.max_ctx} | "
            f"LightningIndexer=ON | Listening on {HOST}:{PORT}"
        )

    def stop(self) -> None:
        self._stop_ev.set()
        self._pending_q.put(None)

    def submit_generate(self, prompt_ids: List[int], max_tokens: int = 2048, stop=None):
        """Thread-safe generator called from HTTP request handler threads."""
        if stop is None:
            stop_list = []
        elif isinstance(stop, str):
            stop_list = [stop] if stop else []
        elif isinstance(stop, list):
            stop_list = [str(s) for s in stop if s]
        else:
            raise ValueError("stop must be a string or list of strings")

        if not prompt_ids:
            prompt_ids = [self.tok.token_to_id("<|im_start|>") or 1]
        if len(prompt_ids) >= self.engine.max_ctx - 32:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds server MAX_CTX {self.engine.max_ctx}")
        max_tokens = max(1, min(int(max_tokens), self.engine.max_ctx - len(prompt_ids) - 16))

        out_q: queue.Queue = queue.Queue()
        cancel_ev = threading.Event()
        with self._req_lock:
            self._req_counter += 1
            rid = self._req_counter
        creq = _ClientReq(
            req_id=rid,
            prompt_ids=[int(x) for x in prompt_ids],
            max_tokens=max_tokens,
            stop_list=stop_list,
            out_q=out_q,
            cancel_ev=cancel_ev,
        )
        self._pending_q.put(creq)
        try:
            while True:
                tag, payload = out_q.get()
                if tag == "item":
                    yield payload
                elif tag == "err":
                    raise payload
                elif tag == "done":
                    break
        finally:
            cancel_ev.set()

    def _emit_delta_and_check_stop(self, creq: _ClientReq) -> bool:
        """Compute safe UTF-8 delta and stop-string match for `creq`; returns True if finished."""
        strm = creq.strm
        assert strm is not None
        full_text = _decode_gen_tokens(self.tok, strm.gen_ids)
        hit_stop = False
        for st in creq.stop_list:
            idx = full_text.find(st)
            if idx != -1:
                full_text = full_text[:idx]
                strm.finished = True
                strm.finish_reason = "stop"
                hit_stop = True
                break

        if not strm.finished and full_text.endswith("\ufffd"):
            safe_text = full_text[:-1]
        else:
            safe_text = full_text

        delta = safe_text[len(creq.prev_text):] if len(safe_text) > len(creq.prev_text) else ""
        if delta:
            creq.prev_text = safe_text

        if strm.finished or hit_stop:
            now = time.perf_counter()
            decode_s = max(1e-6, now - strm.decode_start_t)
            n_comp = len(strm.gen_ids)
            p_len = len(creq.prompt_ids)
            stats = {
                "engine": "q38_adaptive",
                "prompt_tokens": p_len,
                "completion_tokens": n_comp,
                "total_tokens": p_len + n_comp,
                "prefill_s": round(strm.prefill_s, 3),
                "prefill_tok_s": round(p_len / max(1e-6, strm.prefill_s), 1),
                "decode_s": round(decode_s, 3),
                "decode_tok_s": round(n_comp / decode_s, 2),
                "df2_tokens": strm.df2_tokens,
                "df2_cycles": strm.df2_cycles,
                "mean_al": round(strm.df2_tokens / max(1, strm.df2_cycles), 2) if strm.df2_cycles > 0 else 1.0,
                "plain_tokens": strm.plain_tokens,
                "mode_switches": strm.mode_switches,
                "total_s": round(now - creq.t_submit, 3),
            }
            log(
                f"req#{creq.req_id} DONE P={p_len} C={n_comp} pf={stats['prefill_s']:.2f}s "
                f"dec={stats['decode_tok_s']:.1f} tok/s df2={strm.df2_tokens} plain={strm.plain_tokens} "
                f"switches={strm.mode_switches} fin={strm.finish_reason}"
            )
            creq.out_q.put(("item", (delta, strm.finish_reason or "stop", stats)))
            creq.out_q.put(("done", None))
            return True

        if delta:
            creq.out_q.put(("item", (delta, None, None)))
        return False

    def _admit_req(self, creq: _ClientReq) -> None:
        if creq.cancel_ev.is_set():
            creq.out_q.put(("done", None))
            return
        try:
            strm = self.engine.add_stream(
                prompt_ids=creq.prompt_ids,
                max_tokens=creq.max_tokens,
                stop_ids=self.eos_ids,
            )
            creq.strm = strm
            done = self._emit_delta_and_check_stop(creq)
            if done:
                self.engine.remove_stream(strm.sid)
            else:
                self._active_reqs[strm.sid] = creq
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            creq.out_q.put(("err", e))
            creq.out_q.put(("done", None))

    def run_worker_loop(self) -> None:
        """Main-thread continuous-batching TT-Metal execution loop."""
        while not self._stop_ev.is_set():
            # 1. If idle, block until a request (or stop sentinel) arrives
            if not self._active_reqs:
                item = self._pending_q.get()
                if item is None or self._stop_ev.is_set():
                    break
                self._admit_req(item)

            # 2. Drain any queued requests up to capacity so burst arrivals batch immediately!
            while len(self._active_reqs) < self.engine.plain_max_b:
                try:
                    item = self._pending_q.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._stop_ev.set()
                    break
                self._admit_req(item)

            if self._stop_ev.is_set():
                break

            # 3. Drop cancelled client connections immediately (0 leaked KV pages!)
            for sid in list(self._active_reqs.keys()):
                creq = self._active_reqs[sid]
                if creq.cancel_ev.is_set():
                    self._active_reqs.pop(sid, None)
                    self.engine.remove_stream(sid)
                    creq.out_q.put(("done", None))

            if not self._active_reqs:
                continue

            # 4. Run 1 adaptive decode cycle (DF2 if B<=df2_max_b else Plain, zero KV migration!)
            try:
                self.engine.step(trace=True)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                for sid, creq in list(self._active_reqs.items()):
                    self.engine.remove_stream(sid)
                    creq.out_q.put(("err", e))
                    creq.out_q.put(("done", None))
                self._active_reqs.clear()
                continue

            # 5. Stream incremental deltas & finalize finished requests
            for sid in list(self._active_reqs.keys()):
                creq = self._active_reqs[sid]
                done = self._emit_delta_and_check_stop(creq)
                if done:
                    self._active_reqs.pop(sid, None)
                    self.engine.remove_stream(sid)

        # Clean shutdown
        for sid, creq in list(self._active_reqs.items()):
            self.engine.remove_stream(sid)
            creq.out_q.put(("done", None))
        self._active_reqs.clear()
        self.engine.close()


BRIDGE: Optional[AdaptiveServingBridge] = None
REQUEST_STOP = threading.Event()


class OpenAIAdaptiveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:
        pass

    def _send_json(self, code: int, obj) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/health":
            st = BRIDGE.engine.stats() if (BRIDGE and BRIDGE.ready) else {"ready": False, "engine": "q38_adaptive"}
            st["status"] = "ok" if st.get("ready") else "loading"
            st["model"] = MODEL_ID
            st["cards"] = os.environ.get("TT_VISIBLE_DEVICES", "0,1,2,3")
            self._send_json(200, st)
            return
        if path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local-blackhole-tp4-adaptive",
                    "max_model_len": BRIDGE.engine.max_ctx if BRIDGE else 0,
                }],
            })
            return
        self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path not in ("/v1/chat/completions", "/v1/completions", "/chat/completions", "/completions", "/tokenize"):
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
            return
        if BRIDGE is None or not BRIDGE.ready:
            self._send_json(503, {"error": {"message": "Model is still loading", "type": "server_error"}})
            return
        try:
            clen = int(self.headers.get("Content-Length", "0"))
            if clen < 0:
                raise ValueError("negative Content-Length")
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            self._send_json(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
            return
        if not isinstance(req, dict):
            self._send_json(400, {"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}})
            return

        ctk_raw = req.get("chat_template_kwargs")
        if ctk_raw is not None and not isinstance(ctk_raw, dict):
            self._send_json(400, {"error": {"message": "chat_template_kwargs must be an object", "type": "invalid_request_error", "param": "chat_template_kwargs"}})
            return
        ctk = dict(ctk_raw) if isinstance(ctk_raw, dict) else {}
        eb = req.get("extra_body")
        if isinstance(eb, dict) and isinstance(eb.get("chat_template_kwargs"), dict):
            ctk = {**eb["chat_template_kwargs"], **ctk}
        enable_thinking = bool(req.get("enable_thinking", ctk.get("enable_thinking", False)))
        reasoning_effort = req.get("reasoning_effort", ctk.get("reasoning_effort"))
        preserve_thinking = bool(ctk.get("preserve_thinking", True))
        tools = None if req.get("tool_choice") == "none" else req.get("tools")
        if tools is not None and not isinstance(tools, list):
            self._send_json(400, {"error": {"message": "tools must be a list", "type": "invalid_request_error", "param": "tools"}})
            return

        if path == "/tokenize":
            messages = req.get("messages")
            if messages is not None:
                if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                    self._send_json(400, {"error": {"message": "messages must be a list of objects", "type": "invalid_request_error", "param": "messages"}})
                    return
                prompt_str = format_chat_prompt(
                    messages,
                    enable_thinking=enable_thinking,
                    tools=tools,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
            else:
                prompt_val = req.get("prompt", "")
                if isinstance(prompt_val, list):
                    prompt_str = str(prompt_val[0]) if prompt_val else ""
                else:
                    prompt_str = str(prompt_val)
            n_tok = len(BRIDGE.tok.encode(prompt_str).ids)
            self._send_json(200, {"count": n_tok, "tokens": n_tok})
            return

        temp = req.get("temperature")
        if temp is not None:
            if isinstance(temp, bool) or not isinstance(temp, (int, float)):
                self._send_json(400, {"error": {"message": "temperature must be a finite number", "type": "invalid_request_error", "param": "temperature"}})
                return
            temp_f = float(temp)
            if not math.isfinite(temp_f):
                self._send_json(400, {"error": {"message": "temperature must be a finite number", "type": "invalid_request_error", "param": "temperature"}})
                return
            if temp_f != 0.0:
                self._send_json(400, {"error": {"message": "temperature must be 0 (greedy only)", "type": "invalid_request_error", "param": "temperature"}})
                return

        is_chat = "chat" in path
        stream = bool(req.get("stream", False))
        raw_max_tokens = req.get("max_tokens")
        if raw_max_tokens is None:
            raw_max_tokens = req.get("max_completion_tokens")
        if raw_max_tokens is None:
            max_tokens = 2048
        elif isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens < 1:
            self._send_json(400, {"error": {"message": "max_tokens must be a positive integer", "type": "invalid_request_error", "param": "max_tokens"}})
            return
        else:
            max_tokens = raw_max_tokens
        stop = req.get("stop")
        if stop is not None and not isinstance(stop, (str, list)):
            self._send_json(400, {"error": {"message": "stop must be a string or list of strings", "type": "invalid_request_error", "param": "stop"}})
            return
        req_model = str(req.get("model") or MODEL_ID)

        if is_chat:
            messages = req.get("messages")
            if not isinstance(messages, list) or len(messages) == 0 or not all(isinstance(m, dict) for m in messages):
                self._send_json(400, {"error": {"message": "messages must be a non-empty list of objects", "type": "invalid_request_error", "param": "messages"}})
                return
            prompt_str = format_chat_prompt(
                messages,
                enable_thinking=enable_thinking,
                tools=tools,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
            )
        else:
            prompt_val = req.get("prompt", "")
            if isinstance(prompt_val, list):
                prompt_str = str(prompt_val[0]) if prompt_val else ""
            else:
                prompt_str = str(prompt_val)

        prompt_ids = BRIDGE.tok.encode(prompt_str).ids
        cid = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:16]
        created = int(time.time())

        if not stream:
            try:
                chunks = []
                fin = "stop"
                stats = {}
                for delta, fin_r, st in BRIDGE.submit_generate(prompt_ids=prompt_ids, max_tokens=max_tokens, stop=stop):
                    if delta:
                        chunks.append(delta)
                    if fin_r is not None:
                        fin = fin_r
                    if st is not None:
                        stats = st
                text = "".join(chunks)
                usage = {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                }
                if is_chat:
                    resp = {
                        "id": cid, "object": "chat.completion", "created": created, "model": req_model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fin}],
                        "usage": usage, "timings": stats,
                    }
                else:
                    resp = {
                        "id": cid, "object": "text_completion", "created": created, "model": req_model,
                        "choices": [{"index": 0, "text": text, "finish_reason": fin}],
                        "usage": usage, "timings": stats,
                    }
                self._send_json(200, resp)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()

        def sse_send(obj) -> None:
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        try:
            if is_chat:
                sse_send({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })
            fin = "stop"
            stats = {}
            for delta, fin_r, st in BRIDGE.submit_generate(prompt_ids=prompt_ids, max_tokens=max_tokens, stop=stop):
                if delta:
                    if is_chat:
                        sse_send({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        })
                    else:
                        sse_send({
                            "id": cid, "object": "text_completion", "created": created, "model": req_model,
                            "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                        })
                if fin_r is not None:
                    fin = fin_r
                if st is not None:
                    stats = st

            final_obj = {
                "id": cid,
                "object": "chat.completion.chunk" if is_chat else "text_completion",
                "created": created,
                "model": req_model,
                "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": fin}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                },
                "timings": stats,
            }
            if is_chat:
                del final_obj["choices"][0]["text"]
            else:
                del final_obj["choices"][0]["delta"]
            sse_send(final_obj)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                sse_send({"error": {"message": str(e), "type": "server_error"}})
            except Exception:
                pass


def main() -> None:
    global BRIDGE
    srv = ThreadingHTTPServer((HOST, PORT), OpenAIAdaptiveHandler)
    srv.daemon_threads = True
    t_http = threading.Thread(target=srv.serve_forever, name="http-adaptive", daemon=True)
    t_http.start()
    log(f"HTTP listener bound on http://{HOST}:{PORT} (serving /health=loading until READY)...")
    try:
        BRIDGE = AdaptiveServingBridge()
        if REQUEST_STOP.is_set():
            BRIDGE.stop()
        BRIDGE.run_worker_loop()
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
