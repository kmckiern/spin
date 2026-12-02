from pathlib import Path

from setuptools import find_packages, setup

requirements = Path(__file__).with_name("requirements.txt").read_text(encoding="utf-8")
install_requires = [
    line
    for line in map(str.strip, requirements.splitlines())
    if line and not line.startswith("#")
]

setup(
    name="spin",
    version="0.1",
    description="For creating and manipulating systems of spin particles",
    url="http://github.com/kmckiern/spin",
    author="Keri McKiernan",
    author_email="kmckiern@stanford.edu",
    license="MIT",
    packages=find_packages(include=["spin", "spin.*"]),
    install_requires=install_requires,
    zip_safe=False,
)
