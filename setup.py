"""
Setup script for ML project package.
"""

from setuptools import setup, find_packages

setup(
    name="ml-project",
    version="0.1.0",
    description="Machine Learning Pipeline for Social Media Sentiment Analysis",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
        "seaborn",
    ],
    extras_require={
        "dev": [
            "black",
            "jupyter-black", 
            "pylint",
            "pytest",
        ]
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)
