from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="semantic-sonifier",
    version="0.1.0",
    description="AI system that translates images into music by understanding both content and mood",
    author="Suryateja Metta",
    author_email="your.email@example.com",
    packages=["src"]
    + [
        "src." + name
        for name in find_packages("src")
        + find_packages(
            include=["api*", "web*", "models*", "utils*", "data*", "evaluation*"]
        )
    ],
    package_data={
        "src.rag": ["knowledge_base/*.md"],
        "src.evaluation": ["datasets/*.json", "datasets/*.csv"],
    },
    package_dir={
        "src": "src",
        **{
            "src." + name: name
            for name in ("models", "utils", "web", "api", "evaluation", "data")
        },
    },
    install_requires=requirements,
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    keywords="ai music vision multimodal deep-learning",
)
