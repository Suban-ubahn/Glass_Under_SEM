# Compiles the C kernels (ckernels/_kernels.c) during  pip install -e .
# Everything else about the project is declared in pyproject.toml.
# No -march=native: the university nodes share one home directory but not one CPU type.
# -ffp-contract=off: no fused multiply-add, so the single-precision results do not depend on the machine.

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "ckernels._kernels",
            sources=["ckernels/_kernels.c"],
            extra_compile_args=["-O3", "-ffp-contract=off"],
        )
    ]
)
