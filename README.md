# Parallel Data Processing and Machine Learning Workflow with Dask

This project demonstrates a scalable machine learning workflow using **Dask** and **Dask-ML** for parallel data processing, feature preparation, model training, and evaluation.

The goal is to show how a data science pipeline can be designed for datasets that are too large for a single-machine Pandas workflow, while still keeping the project reproducible and easy to understand.

## Project Overview

The workflow includes:

- Parallel data loading with Dask DataFrames
- Data cleaning and missing-value handling
- Feature engineering and preprocessing
- Train/test splitting
- Scalable model training with Dask-ML
- Evaluation using common classification metrics
- Discussion of how the workflow can be extended to cloud or distributed environments

## Tech Stack

- Python
- Dask
- Dask-ML
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook

## Repository Structure

```text
dask-machine-learning-workflow/
├── data/
│   └── sample_customer_data.csv
├── docs/
│   └── deployment_notes.md
├── notebooks/
│   └── dask_ml_workflow.ipynb
├── outputs/
│   └── metrics_summary.csv
├── src/
│   ├── generate_sample_data.py
│   └── dask_ml_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate sample data:

```bash
python src/generate_sample_data.py
```

Run the Dask ML pipeline:

```bash
python src/dask_ml_pipeline.py
```

## Sample Results

The pipeline saves evaluation metrics to:

```text
outputs/metrics_summary.csv
```

Metrics include:

- Accuracy
- Precision
- Recall
- F1-score

## Key Learning Outcomes

This project demonstrates how to structure a scalable machine learning workflow using Dask for larger-than-memory style processing. It also shows how a traditional ML workflow can be adapted for parallel computation using Dask-ML components.

## Portfolio Relevance

This project is part of my data engineering and machine learning portfolio. It highlights practical experience with scalable data processing, model training, evaluation, and production-style project organization.
