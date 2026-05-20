# beyond_flat_tables

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

This project investigates relational machine learning, where data is distributed across multiple interlinked tables connected through primary–foreign key relationships rather than a single flat feature matrix, and evaluates whether explicitly modeling this relational structure improves predictive performance compared to standard flat-table approaches; it compares methods ranging from classical tree-based models to modern graph neural networks within a relational deep learning framework that treats databases as heterogeneous graphs, using RelBench as a standardized benchmark providing datasets, tasks, and evaluation protocols to ensure consistent and reproducible empirical analysis.

## Project Organization

Here's the current repository layout (simplified):

```
├── code_mermaid 2           <- Tools/resources for Mermaid diagrams
├── LICENSE                 <- Project license
├── Makefile                <- Convenience commands (e.g., `make data`)
├── README.md               <- Top-level project documentation
├── pyproject.toml          <- Project configuration and dependencies
├── requirements.txt        <- Reproducible Python environment
├── project tracking.md     <- Project tracking notes

├── beyond_flat_tables/     <- Main source package
│   ├── __init__.py
│   ├── config.py           <- Shared variables and configuration
│   ├── base/               <- Core modules and reusable classes
│   └── utils/              <- Utility functions

├── config/                 <- Configuration files (deployment/CI, etc.)

├── data/                   <- Data (subfolders)
│   ├── external            <- Third-party sources
│   ├── interim             <- Intermediate transformed data
│   ├── processed           <- Final datasets for modeling
│   └── raw                 <- Original immutable dumps

├── docs/                   <- Documentation (e.g., MkDocs)
├── models/                 <- Trained models and artifacts
├── notebooks/              <- Jupyter notebooks for exploration and demos
├── references/             <- Data dictionaries and reference materials

├── reports/                <- Generated reports
│   └── figures             <- Exported figures and graphics

```

If you'd like me to add per-folder descriptions or a minimal install/run script, tell me.

--------

