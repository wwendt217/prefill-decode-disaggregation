from setuptools import setup, find_packages

setup(
    name="disaggregate",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
    ],
    extras_require={
        "triton": ["triton>=2.1.0"],
        "examples": ["transformers>=4.36.0", "accelerate>=0.25.0"],
    },
    python_requires=">=3.9",
    description="Prefill/decode disaggregation for HuggingFace LLMs",
)
