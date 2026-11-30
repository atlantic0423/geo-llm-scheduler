"""Build the isolated native extension for the currently selected Python ABI."""

from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext  # type: ignore[import-not-found]
from setuptools import setup  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "geo_llm_scheduler" / "neural_timing" / "native.cpp"

if __name__ == "__main__":
    setup(
        name="neural-timing-step1-native",
        packages=[],
        py_modules=[],
        ext_modules=[
            Pybind11Extension(
                "_neural_timing",
                [str(SOURCE)],
                cxx_std=20,
                extra_compile_args=["/O2", "/fp:precise", "/utf-8"],
            )
        ],
        cmdclass={"build_ext": build_ext},
    )
