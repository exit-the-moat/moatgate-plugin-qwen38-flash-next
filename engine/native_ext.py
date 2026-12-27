"""Auto-compile and resolve bundled C shared libraries into a writable cache dir.

Safe when the plugin's ``engine/`` directory is read-only: compiles atomically via
``<so>.tmp.<pid>.<tid>`` + ``os.replace`` into ``MOATGATE_NATIVE_CACHE_DIR`` or
``<MOATGATE_CACHE_DIR>/native`` (falling back to ``TT_METAL_CACHE/native`` or
``/tmp/moatgate-native``).
"""
from __future__ import annotations

import os
import subprocess
import threading
import uuid
from pathlib import Path

_LOCK = threading.Lock()
_ENGINE_DIR = Path(__file__).resolve().parent


def _native_cache_dir() -> Path:
    explicit = os.environ.get("MOATGATE_NATIVE_CACHE_DIR", "").strip()
    if explicit:
        p = Path(explicit)
    else:
        base = (
            os.environ.get("MOATGATE_CACHE_DIR", "").strip()
            or os.environ.get("TT_METAL_CACHE", "").strip()
            or "/tmp/moatgate-native"
        )
        p = Path(base)
        if p.name != "native":
            p = p / "native"
    try:
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        fallback = Path("/tmp/moatgate-native")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def ensure_so(
    src_name: str,
    so_name: str,
    cflags: tuple[str, ...] = (),
    ldflags: tuple[str, ...] = ("-lm",),
) -> str:
    """Return path to an up-to-date shared library, compiling atomically on miss."""
    src = _ENGINE_DIR / src_name
    src_mtime = src.stat().st_mtime if src.is_file() else 0.0

    # 1. Prefer cache dir (matches serve.sh pre-compilation target).
    cdir = _native_cache_dir()
    cached_so = cdir / so_name
    if cached_so.is_file() and cached_so.stat().st_size > 0 and cached_so.stat().st_mtime >= src_mtime:
        return str(cached_so)

    # 2. Accept prebuilt library alongside source in engine/ if up to date.
    local_so = _ENGINE_DIR / so_name
    if local_so.is_file() and local_so.stat().st_size > 0 and local_so.stat().st_mtime >= src_mtime:
        return str(local_so)

    if not src.is_file():
        raise FileNotFoundError(f"Missing C source {src} and prebuilt {so_name}")

    with _LOCK:
        if cached_so.is_file() and cached_so.stat().st_size > 0 and cached_so.stat().st_mtime >= src_mtime:
            return str(cached_so)
        tmp = cdir / f"{so_name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            *cflags,
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(tmp),
            *ldflags,
        ]
        try:
            subprocess.check_call(cmd)
            os.replace(tmp, cached_so)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return str(cached_so)
