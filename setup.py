"""
Setup script for Weather Classification package
"""
from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    requirements = [
        line.strip()
        for line in requirements_file.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="weather-classification",
    version="1.0.0",
    description="Weather classification from images using deep learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Weather Classification Team",
    author_email="",
    url="https://github.com/yourusername/weather-classification",
    packages=find_packages(),
    package_dir={"": "."},
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "weather-train=src.train:train",
            "weather-infer=src.infer:infer_image",
            "weather-web=src.web_app:create_interface",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    license="MIT",
    include_package_data=True,
    zip_safe=False,
)

