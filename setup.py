from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name = "guns_object_detection",
    version = "0.1",
    author = "Tong_Duy_An",
    packages = find_packages(),
    install_requires = requirements
)