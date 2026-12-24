"""Shared local ``pytest`` infrastructure for the ``ultimate_project`` test suite.

Provides:

1. Sandbox-safe environment isolation: ``MPLCONFIGDIR``, ``XDG_CONFIG_HOME``, and
   ``XDG_CACHE_HOME`` (with ``astropy/`` pre-created) are redirected into a temporary
   directory whenever they are unset or point at a non-writable location (e.g. a
   read-only ``$HOME``). The redirect happens in ``pytest_configure`` so it precedes
   any module-level ``matplotlib`` / ``astropy`` import during collection, and an
   ``autouse`` fixture re-asserts it for every test.
2. Deterministic per-test ``random`` / ``numpy`` / ``torch`` RNG seeding derived from the
   test node id (stable across test ordering and ``-k`` selection).
3. ``require_loopback_tcp_port()``: skips ``gloo`` DDP tests in ``< 0.1 s`` when loopback TCP
   connect is blocked instead of hanging indefinitely in ``init_process_group``.
4. A plugin-tolerant per-test timeout (``600 s``) used only when ``pytest-timeout`` is not
   installed, so bare ``pytest`` works offline without unknown-config warnings.
5. Shared miniature pupil and SPECULA exposure builders.
6. Centralized device selection (``best_test_device()`` and ``configured_test_devices()``):
   defaults to the single best available device (``cuda`` > ``mps`` > ``cpu``), expanding to
   all available devices (``["cpu", ...]``) when ``--all-devices`` or
   ``ULTIMATE_TEST_ALL_DEVICES=1`` is supplied.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import tempfile
import threading
from typing import Any, Iterator
import zlib

import pytest

DEFAULT_TEST_TIMEOUT_S = 600
ALL_DEVICES_ENV_VAR = "ULTIMATE_TEST_ALL_DEVICES"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})
_ALL_DEVICES_CLI_FLAG = False
_SANDBOX_ENV_KEYS = ("MPLCONFIGDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")
_SANDBOX_ENV: dict[str, str] = {}
_SANDBOX_ROOT: Path | None = None
_SANDBOX_ROOT_OWNED = False


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register ``--all-devices`` opt-in cross-device test matrix CLI flag."""
    parser.addoption(
        "--all-devices",
        action="store_true",
        default=False,
        help=(
            "Run parametrized device tests across all available devices (CPU + MPS/CUDA) "
            f"instead of only the single best available device (also enabled by {ALL_DEVICES_ENV_VAR}=1)."
        ),
    )


# ---------------------------------------------------------------------------
# 1. Sandbox-safe MPLCONFIGDIR / XDG_* isolation
# ---------------------------------------------------------------------------


def _is_writable_dir(path_str: str | None) -> bool:
    if not path_str:
        return False
    path = Path(path_str)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    if not os.access(path, os.W_OK | os.X_OK):
        return False
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".pytest_write_probe_", delete=True):
            pass
    except OSError:
        return False
    return True


def _resolve_sandbox_root(config: pytest.Config) -> Path:
    global _SANDBOX_ROOT_OWNED
    factory = getattr(config, "_tmp_path_factory", None)
    if factory is not None:
        try:
            return Path(factory.mktemp("sandbox_env", numbered=True))
        except OSError:
            pass
    _SANDBOX_ROOT_OWNED = True
    return Path(tempfile.mkdtemp(prefix="ultimate_pytest_env_"))


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Record ``--all-devices`` and redirect non-writable/unset MPLCONFIGDIR and XDG_* before collection."""
    global _SANDBOX_ROOT, _ALL_DEVICES_CLI_FLAG
    _ALL_DEVICES_CLI_FLAG = bool(config.getoption("--all-devices", default=False))
    for key in _SANDBOX_ENV_KEYS:
        current = os.environ.get(key)
        if _is_writable_dir(current):
            _SANDBOX_ENV[key] = str(current)
            continue
        if _SANDBOX_ROOT is None:
            _SANDBOX_ROOT = _resolve_sandbox_root(config)
        target = _SANDBOX_ROOT / key.lower()
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
        _SANDBOX_ENV[key] = str(target)
    for key in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        (Path(_SANDBOX_ENV[key]) / "astropy").mkdir(parents=True, exist_ok=True)

    # When pytest-timeout is installed but no --timeout / ini timeout was given, default to 600 s.
    env_timeout = getattr(config, "_env_timeout", None)
    if _timeout_plugin_active(config) and env_timeout is not None and not getattr(env_timeout, "timeout", None):
        try:
            config._env_timeout = env_timeout._replace(timeout=float(DEFAULT_TEST_TIMEOUT_S))  # type: ignore[attr-defined]
        except (AttributeError, TypeError, ValueError):
            pass


def pytest_unconfigure(config: pytest.Config) -> None:
    global _ALL_DEVICES_CLI_FLAG
    _ALL_DEVICES_CLI_FLAG = False
    if _SANDBOX_ROOT_OWNED and _SANDBOX_ROOT is not None:
        shutil.rmtree(_SANDBOX_ROOT, ignore_errors=True)


@pytest.fixture(autouse=True)
def _sandbox_safe_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Re-assert sandbox-safe MPLCONFIGDIR / XDG_* for every test (tests may mutate os.environ)."""
    for key, value in _SANDBOX_ENV.items():
        monkeypatch.setenv(key, value)
    yield


# ---------------------------------------------------------------------------
# 2. Deterministic per-test RNG seeding
# ---------------------------------------------------------------------------


def seed_for_nodeid(nodeid: str) -> int:
    """Stable 31-bit seed derived from a pytest node id."""
    return zlib.crc32(nodeid.encode("utf-8")) & 0x7FFFFFFF


@pytest.fixture(autouse=True)
def _deterministic_rng(request: pytest.FixtureRequest) -> Iterator[int]:
    seed = seed_for_nodeid(request.node.nodeid)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - torch is a hard dependency
        pass
    yield seed


# ---------------------------------------------------------------------------
# 3. Loopback TCP guard for gloo DDP tests
# ---------------------------------------------------------------------------


def require_loopback_tcp_port() -> int:
    """Return a free loopback TCP port, or ``pytest.skip`` when loopback connect is blocked.

    Performs a real ``listen`` + ``connect`` round-trip with a ``0.5 s`` timeout so restricted
    sandboxes skip immediately instead of hanging inside ``torch.distributed`` rendezvous.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            probe_port = int(srv.getsockname()[1])
            with socket.create_connection(("127.0.0.1", probe_port), timeout=0.5):
                pass
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
    except OSError:
        pytest.skip("Sandbox restricts loopback TCP connect for 2-rank gloo DDP; runs in unsandboxed pytest")


@pytest.fixture
def loopback_tcp_port() -> int:
    return require_loopback_tcp_port()


# ---------------------------------------------------------------------------
# 4. Plugin-tolerant per-test timeout (only when pytest-timeout is absent)
# ---------------------------------------------------------------------------


def _timeout_plugin_active(config: pytest.Config) -> bool:
    return config.pluginmanager.hasplugin("timeout")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[Any]:
    use_alarm = (
        not _timeout_plugin_active(item.config)
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
        and item.get_closest_marker("slow") is None
    )
    if not use_alarm:
        yield
        return

    def _on_timeout(_signum: int, _frame: Any) -> None:
        pytest.fail(f"Test exceeded {DEFAULT_TEST_TIMEOUT_S} s local timeout", pytrace=False)

    previous = signal.signal(signal.SIGALRM, _on_timeout)
    signal.alarm(DEFAULT_TEST_TIMEOUT_S)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


# ---------------------------------------------------------------------------
# 5. Shared miniature pupil / SPECULA exposure builders
# ---------------------------------------------------------------------------


def make_mini_pupil(side: int = 256, lit: int = 16) -> "Any":
    """``[side, side]`` float32 pupil with a ``lit x lit`` illuminated top-left block (``lit / 8`` subapertures)."""
    import torch

    pupil = torch.zeros(side, side, dtype=torch.float32)
    pupil[0:lit, 0:lit] = 1.0
    return pupil


def write_mini_specula_exposure(
    exp_dir: Path,
    pupil: "Any",
    *,
    seed: int,
    run_id: str | None = None,
    with_probe: bool = False,
    t_steps: int = 4,
    modes: int = 702,
) -> None:
    """Write a miniature SPECULA closed-loop exposure (``2 ms`` cadence, ``1``-step delayed DM commands)."""
    import numpy as np

    exp_dir.mkdir(parents=True, exist_ok=True)
    step_ns = 2_000_000
    rng = np.random.default_rng(seed)
    frames = rng.uniform(0.5, 12.0, size=(t_steps, 224, 224)).astype(np.float32)
    commands = rng.normal(0.0, 0.4, size=(t_steps, modes)).astype(np.float32)
    ticks = np.arange(t_steps, dtype=np.int64) * step_ns + 10 * step_ns

    pupil_np = pupil.numpy() if hasattr(pupil, "numpy") else np.asarray(pupil)
    np.save(exp_dir / "pupil.npy", pupil_np.astype(np.float32))
    np.save(exp_dir / "shwfs_frames.npy", frames)
    np.save(exp_dir / "dm_commands.npy", commands)
    np.save(exp_dir / "time_ticks.npy", ticks)
    np.save(exp_dir / "dm_command_time_ticks.npy", ticks - step_ns)
    meta: dict[str, object] = {"applied_command_delay_steps": 1}
    if run_id is not None:
        meta["run_id"] = run_id
    (exp_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if with_probe:
        np.savez(
            exp_dir / "probe.npz",
            values=rng.normal(0.0, 1.2, size=(2, 3)).astype(np.float32),
            frame_positions=np.array([0.5, 2.5], dtype=np.float32),
        )


@pytest.fixture
def mini_pupil() -> "Any":
    return make_mini_pupil()


REPO_ROOT = Path(__file__).resolve().parent.parent


def subprocess_env_with_src(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Copy of ``os.environ`` with ``REPO_ROOT/src`` prepended to ``PYTHONPATH``."""
    env = os.environ.copy()
    src_str = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str
    if extra:
        env.update(extra)
    return env


# ---------------------------------------------------------------------------
# 6. Centralized single-best-device selection with --all-devices opt-in
# ---------------------------------------------------------------------------


def _all_devices_enabled() -> bool:
    if _ALL_DEVICES_CLI_FLAG:
        return True
    raw = os.environ.get(ALL_DEVICES_ENV_VAR)
    if raw is None:
        return False
    return raw.strip().lower() in _TRUTHY_ENV_VALUES


def best_test_device() -> Any:
    """Return the single best available PyTorch device (``cuda`` > ``mps`` > ``cpu``)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def configured_test_devices(*, as_str: bool = False) -> list[Any]:
    """Return ``[best_test_device()]`` by default, or deduplicated ``["cpu", ...]`` under ``--all-devices``."""
    import torch

    best = best_test_device()
    if not _all_devices_enabled():
        names = [best.type]
    else:
        names = ["cpu"]
        if torch.backends.mps.is_available() and "mps" not in names:
            names.append("mps")
        if torch.cuda.is_available() and "cuda" not in names:
            names.append("cuda")
        if best.type not in names:
            names.append(best.type)
    if as_str:
        return list(names)
    return [torch.device(name) for name in names]


__all__ = [
    "ALL_DEVICES_ENV_VAR",
    "DEFAULT_TEST_TIMEOUT_S",
    "REPO_ROOT",
    "best_test_device",
    "configured_test_devices",
    "make_mini_pupil",
    "require_loopback_tcp_port",
    "seed_for_nodeid",
    "subprocess_env_with_src",
    "write_mini_specula_exposure",
]
