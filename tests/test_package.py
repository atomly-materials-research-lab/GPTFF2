import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import gptff2
from gptff2.runtime import GPTFF2Potential as RuntimeGPTFF2Potential


def test_top_level_package_defines_version_and_public_api() -> None:
    assert gptff2.__file__.endswith("gptff2/__init__.py")
    assert isinstance(gptff2.__version__, str)
    assert gptff2.__version__
    assert set(gptff2.__all__) == {"DEFAULT_MODEL_NAME", "GPTFF2Potential", "available_models"}
    assert all(hasattr(gptff2, name) for name in gptff2.__all__)
    assert gptff2.GPTFF2Potential is RuntimeGPTFF2Potential
    assert gptff2.GPTFF2Potential is gptff2.GPTFF2Potential
    assert gptff2.DEFAULT_MODEL_NAME in gptff2.available_models()


def test_top_level_potential_is_loaded_lazily_and_cached() -> None:
    code = """
import sys
import gptff2

assert "gptff2.runtime" not in sys.modules
first = gptff2.GPTFF2Potential
assert "gptff2.runtime" in sys.modules
assert first is gptff2.GPTFF2Potential
"""

    subprocess.run([sys.executable, "-c", code], check=True)


def test_version_fallback_matches_package_layout(monkeypatch) -> None:
    def missing_distribution(_name: str) -> str:
        raise PackageNotFoundError

    monkeypatch.setattr(gptff2, "version", missing_distribution)

    pyproject_path = Path(gptff2.__file__).resolve().parent.parent / "pyproject.toml"
    expected = "0.1.0" if pyproject_path.is_file() else "0+unknown"
    assert gptff2._resolve_version() == expected
