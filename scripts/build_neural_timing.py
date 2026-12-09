"""Build the isolated native extension for the currently selected Python ABI."""

import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext  # type: ignore[import-not-found]
from setuptools import setup  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "geo_llm_scheduler" / "neural_timing" / "native.cpp"
WINDOWS = sys.platform == "win32"

if __name__ == "__main__":
    setup(
        name="neural-timing-step1-native",
        packages=[],
        py_modules=[],
        ext_modules=[
            Pybind11Extension(
                "_neural_timing",
                [str(SOURCE)],
                cxx_std=17,
                extra_compile_args=["/O2", "/fp:precise", "/utf-8"]
                if WINDOWS
                else ["-O2", "-fPIC", "-fno-fast-math", "-ffp-contract=off", "-pthread"],
                extra_link_args=[] if WINDOWS else ["-pthread"],
            )
        ],
        cmdclass={"build_ext": build_ext},
    )
