"""
MCP server: run_python
Uses a persistent cached venv so repeated calls are fast (no venv rebuild each time).
matplotlib plots are auto-captured as PNG and returned as base64.
"""
import base64, json, os, subprocess, sys, tempfile, textwrap, threading
from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("python-runner")

PYTHON_BIN  = sys.executable
MAX_TEXT    = 6000
CACHE_DIR   = Path.home() / ".jarvis_pyrunner_cache"
VENV_DIR    = CACHE_DIR / "venv"
PKG_DB_FILE = CACHE_DIR / "installed_packages.json"
_venv_lock  = threading.Lock()

# Common packages pre-installed in the cached venv so first run is fast
PREINSTALLED = [
    "matplotlib", "numpy", "pandas", "scipy", "seaborn",
    "requests", "pillow", "scikit-learn", "yfinance", "plotly",
]

# Injected at the top of every script — redirects plt.show() to save PNG
_PREAMBLE = """\
import os as __os
__JPLOT_DIR = __os.environ.get('JARVIS_PLOT_DIR', '.')
__jplot_n   = [0]
try:
    import matplotlib as __mpl
    __mpl.use('Agg')
    import matplotlib.pyplot as __plt
    def __jshow(*a, **kw):
        __jplot_n[0] += 1
        __fname = __os.path.join(__JPLOT_DIR, f'plot_{__jplot_n[0]:03d}.png')
        __plt.savefig(__fname, dpi=120, bbox_inches='tight')
        print(f'[chart → {__fname}]')
    __plt.show = __jshow
except ImportError:
    pass
# ── user script ────────────────────────────────────────────────────────────
"""


def _venv_python() -> Path:
    return VENV_DIR / "bin" / "python"


def _load_pkg_db() -> set[str]:
    try:
        return set(json.loads(PKG_DB_FILE.read_text()))
    except Exception:
        return set()


def _save_pkg_db(pkgs: set[str]):
    PKG_DB_FILE.write_text(json.dumps(sorted(pkgs)))


def _ensure_venv():
    """Create the cached venv and pre-install common packages if needed."""
    with _venv_lock:
        if _venv_python().exists():
            return   # already ready

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [PYTHON_BIN, "-m", "venv", str(VENV_DIR)],
            check=True, capture_output=True,
        )
        # pre-install common packages
        subprocess.run(
            [str(_venv_python()), "-m", "pip", "install", "--quiet", *PREINSTALLED],
            capture_output=True,
        )
        _save_pkg_db(set(p.lower() for p in PREINSTALLED))


def _ensure_packages(packages: list[str]) -> str | None:
    """Install any packages not yet in the cached venv. Returns error string or None."""
    if not packages:
        return None
    with _venv_lock:
        installed = _load_pkg_db()
        missing = [p for p in packages if p.lower() not in installed]
        if not missing:
            return None
        r = subprocess.run(
            [str(_venv_python()), "-m", "pip", "install", "--quiet", *missing],
            capture_output=True, text=True, timeout=120,
        )
        if r.returncode != 0:
            return r.stderr[:1500]
        installed.update(p.lower() for p in missing)
        _save_pkg_db(installed)
    return None


# ── warm up the venv at import time (background thread) ──────────────────────
threading.Thread(target=_ensure_venv, daemon=True).start()


@mcp.tool()
def run_python(
    script: str,
    packages: list[str] | None = None,
    timeout: int = 60,
) -> str:
    """
    Execute a Python script using a persistent cached venv (fast — no rebuild each call).
    matplotlib plots are auto-captured: plt.show() saves PNGs instead of opening a window.
    Returns JSON: {"stdout": str, "stderr": str, "exit_code": int, "images": [base64png,…]}.

    Args:
        script:   Python source code to run.
        packages: Additional pip packages to install if not already cached.
        timeout:  Max seconds the script may run (default 60).
    """
    packages = [p for p in (packages or []) if p]

    # ensure venv exists (blocks if first-ever call)
    _ensure_venv()

    # install any missing packages
    err = _ensure_packages(packages)
    if err:
        return json.dumps({"stdout": "", "stderr": err, "exit_code": 1, "images": []})

    with tempfile.TemporaryDirectory(prefix="jarvis_run_") as tmpdir:
        tmp      = Path(tmpdir)
        plot_dir = tmp / "plots"
        plot_dir.mkdir()
        script_file = tmp / "script.py"
        script_file.write_text(_PREAMBLE + textwrap.dedent(script))

        result = subprocess.run(
            [str(_venv_python()), str(script_file)],
            capture_output=True, text=True, timeout=timeout, cwd=str(tmp),
            env={**os.environ, "JARVIS_PLOT_DIR": str(plot_dir)},
        )

        stdout = (result.stdout or "")[:MAX_TEXT]
        stderr = (result.stderr or "")[:2000]

        images = [
            base64.b64encode(p.read_bytes()).decode()
            for p in sorted(plot_dir.glob("*.png"))
        ]

        return json.dumps({
            "stdout":    stdout,
            "stderr":    stderr,
            "exit_code": result.returncode,
            "images":    images,
        })


if __name__ == "__main__":
    mcp.run()
