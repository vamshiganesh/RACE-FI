from __future__ import annotations

from setuptools import find_packages, setup


setup(
    name="race-fi",
    version="0.1.0",
    description="FI-RPPC research platform (RACE-FI)",
    packages=find_packages(),
    include_package_data=True,
    python_requires=">=3.11",
)

