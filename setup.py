# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import os
import platform
import subprocess
from setuptools import Distribution, find_packages, setup

this_dir = os.path.dirname(os.path.abspath(__file__))

rev = os.getenv("QLA_VERSION_SUFFIX", "")
if not rev:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        rev = "+" + subprocess.check_output(cmd, cwd=this_dir).decode("ascii").rstrip()
    except Exception:
        rev = ""

has_precompiled = os.path.isfile(
    os.path.join(this_dir, "flash_qla", "precompiled", "manifest.json")
)

extra_kwargs = {}
if has_precompiled:
    try:
        from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class BinaryDistribution(Distribution):
        def has_ext_modules(self):
            return True

    class _PrecompiledBdistWheel(_bdist_wheel):
        def get_tag(self):
            _, _, plat = super().get_tag()
            if plat == "any":
                plat = f"linux_{platform.machine()}"
            return "py3", "none", plat

    extra_kwargs["distclass"] = BinaryDistribution
    extra_kwargs["cmdclass"] = {"bdist_wheel": _PrecompiledBdistWheel}

setup(
    name="flash_qla",
    version="0.1.4" + rev,
    description="FlashQLA: Fused TileLang kernels for Linear Attention",
    long_description=open("README.md", encoding="utf8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tools", "tools.*"]),
    package_data={
        "": ["coefs/*.csv"],
        "flash_qla": ["precompiled/manifest.json", "precompiled/kernels/*.so"],
    },
    license="MIT",
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.8",
        "tilelang>=0.1.12",
    ],
    zip_safe=False,
    **extra_kwargs,
)
