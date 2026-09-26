"""
Integration tests for the pyrunner MCP server.

Covers the bugs fixed in this project:
  - Slow first run (fixed with persistent cached venv)
  - matplotlib plots captured as base64 PNG instead of opening a window
  - Extra packages installable at call time
  - Timeout enforced; script doesn't hang forever
  - Syntax errors return a clean error, not a crash

Run with: python -m pytest tests/test_pyrunner_mcp.py -v
"""
import sys, os, json, time
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(__file__))

import pytest
from conftest import mcp_ok, mcp_call


# ── helpers ───────────────────────────────────────────────────────────────────

def _parse(raw: str) -> dict:
    try:
        return json.loads(raw)
    except Exception:
        return {}


# ── fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def mcp(mcp):    # re-uses the session-scoped fixture from conftest
    return mcp


# ── tests ─────────────────────────────────────────────────────────────────────

class TestPyrunnerMCP:

    # -- basic execution -------------------------------------------------------

    def test_hello_world(self, mcp):
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": "print('hello world')"})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "hello world" in d.get("stdout", "")

    def test_arithmetic(self, mcp):
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": "print(2 ** 10)"})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "1024" in d.get("stdout", "")

    def test_multiline_script(self, mcp):
        script = "\n".join([
            "total = 0",
            "for i in range(1, 101):",
            "    total += i",
            "print(total)",
        ])
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "5050" in d.get("stdout", "")

    # -- pre-installed packages -----------------------------------------------

    def test_numpy_available(self, mcp):
        script = "import numpy as np; print(np.sum([1,2,3]))"
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "6" in d.get("stdout", "")

    def test_pandas_available(self, mcp):
        script = "import pandas as pd; df = pd.DataFrame({'a':[1,2]}); print(df['a'].sum())"
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "3" in d.get("stdout", "")

    def test_yfinance_available(self, mcp):
        script = "import yfinance; print('yfinance ok')"
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "yfinance ok" in d.get("stdout", "")

    # -- matplotlib plot capture (key feature) --------------------------------

    def test_matplotlib_plot_captured_as_image(self, mcp):
        """plt.show() must save a PNG, not open a window."""
        script = "\n".join([
            "import matplotlib.pyplot as plt",
            "plt.plot([1, 2, 3], [4, 5, 6])",
            "plt.title('test')",
            "plt.show()",
        ])
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0, f"stderr: {d.get('stderr')}"
        images = d.get("images", [])
        assert len(images) >= 1, "expected at least one captured PNG"
        # valid base64 starts with iVBOR (PNG magic in base64)
        assert images[0].startswith("iVBOR"), "image does not look like a PNG"

    def test_multiple_plots_captured(self, mcp):
        script = "\n".join([
            "import matplotlib.pyplot as plt",
            "plt.figure(); plt.plot([1,2]); plt.show()",
            "plt.figure(); plt.bar(['a','b'],[3,4]); plt.show()",
        ])
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert len(d.get("images", [])) == 2

    # -- extra package install at call time -----------------------------------

    def test_extra_package_install(self, mcp):
        script = "import tabulate; print('tabulate ok')"
        raw = mcp_call(mcp, "pyrunner__run_python",
                       {"script": script, "packages": ["tabulate"]})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert "tabulate ok" in d.get("stdout", "")

    # -- error handling -------------------------------------------------------

    def test_syntax_error_returns_nonzero(self, mcp):
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": "def broken(:"})
        d = _parse(raw)
        assert d.get("exit_code") != 0
        assert d.get("stderr", "") != ""

    def test_runtime_error_captured_in_stderr(self, mcp):
        raw = mcp_call(mcp, "pyrunner__run_python",
                       {"script": "raise ValueError('intentional error')"})
        d = _parse(raw)
        assert d.get("exit_code") != 0
        assert "ValueError" in d.get("stderr", "")

    def test_import_error_captured(self, mcp):
        raw = mcp_call(mcp, "pyrunner__run_python",
                       {"script": "import nonexistent_pkg_xyz"})
        d = _parse(raw)
        assert d.get("exit_code") != 0

    # -- timeout ---------------------------------------------------------------

    def test_timeout_enforced(self, mcp):
        raw = mcp_call(mcp, "pyrunner__run_python",
                       {"script": "import time; time.sleep(120)", "timeout": 3})
        d = _parse(raw)
        # should return quickly with a timeout indication
        assert d.get("exit_code") != 0 or "timed out" in d.get("stderr", "").lower() \
               or "timed out" in d.get("stdout", "").lower() \
               or d.get("exit_code") == -1

    # -- stdout truncation sentinel -------------------------------------------

    def test_stdout_not_missing_on_large_output(self, mcp):
        script = "for i in range(200): print('line', i)"
        raw = mcp_call(mcp, "pyrunner__run_python", {"script": script})
        d = _parse(raw)
        assert d.get("exit_code") == 0
        assert len(d.get("stdout", "")) > 0
