from setuptools import setup, find_packages

setup(
    name="py7wonders-ml",
    version="0.1.0",
    description="ML training infrastructure for 7 Wonders AI",
    packages=find_packages(where="."),
    package_dir={"": "."},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
        "matplotlib>=3.7",
    ],
)
