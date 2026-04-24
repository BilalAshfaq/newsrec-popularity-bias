from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt


# Output directory helpers

def get_output_dir() -> Path:
    """
    Returns the output directory path and creates it if needed.
    Assumes utils.py is inside the project root.
    """
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def timestamp_str() -> str:
    """
    Small timestamp string for filenames.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# Metrics saving helpers

def save_metrics_json(
    model_name: str,
    metrics: Dict[str, float],
    filename: Optional[str] = None,
) -> Path:
    """
    Save one model's metrics to a JSON file.
    """
    output_dir = get_output_dir()

    if filename is None:
        filename = f"{model_name}_metrics_{timestamp_str()}.json"

    path = output_dir / filename

    payload = {
        "model": model_name,
        "metrics": metrics,
        "saved_at": datetime.now().isoformat(),
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return path


def save_metrics_txt(
    model_name: str,
    metrics: Dict[str, float],
    filename: Optional[str] = None,
) -> Path:
    """
    Save one model's metrics to a human-readable text file.
    """
    output_dir = get_output_dir()

    if filename is None:
        filename = f"{model_name}_metrics_{timestamp_str()}.txt"

    path = output_dir / filename

    with path.open("w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Saved at: {datetime.now().isoformat()}\n\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.6f}\n")

    return path


def append_metrics_csv(
    model_name: str,
    metrics: Dict[str, float],
    filename: str = "all_metrics.csv",
) -> Path:
    """
    Append one row of metrics to a CSV file in the output directory.
    Useful for building a single experiment table across runs.
    """
    output_dir = get_output_dir()
    path = output_dir / filename

    fieldnames = ["timestamp", "model"] + list(metrics.keys())
    row = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        **metrics,
    }

    file_exists = path.exists()

    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return path


def save_all_metrics_json(
    all_metrics: Dict[str, Dict[str, float]],
    filename: Optional[str] = None,
) -> Path:
    """
    Save metrics for multiple models in one JSON file.
    Example:
    {
      "mp": {"MRR@10": ..., "Recall@10": ..., "nDCG@10": ...},
      "cooc": {...}
    }
    """
    output_dir = get_output_dir()

    if filename is None:
        filename = f"all_metrics_{timestamp_str()}.json"

    path = output_dir / filename

    payload = {
        "saved_at": datetime.now().isoformat(),
        "results": all_metrics,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return path


# Popularity saving helpers

def save_popularity_json(
    popularity_results: Dict[str, float],
    filename: Optional[str] = None,
) -> Path:
    """
    Save average popularity results to JSON.
    """
    output_dir = get_output_dir()

    if filename is None:
        filename = f"popularity_{timestamp_str()}.json"

    path = output_dir / filename

    payload = {
        "saved_at": datetime.now().isoformat(),
        "results": popularity_results,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return path


def append_popularity_csv(
    model_name: str,
    avg_popularity: float,
    filename: str = "all_popularity.csv",
) -> Path:
    """
    Append one row of popularity result to CSV.
    """
    output_dir = get_output_dir()
    path = output_dir / filename

    fieldnames = ["timestamp", "model", "avg_popularity"]
    row = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        "avg_popularity": avg_popularity,
    }

    file_exists = path.exists()

    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return path


# Plot helpers

def save_bar_plot(
    values: Dict[str, float],
    title: str,
    ylabel: str,
    filename: str,
) -> Path:
    """
    Save a bar plot from a dictionary of name -> value.
    """
    output_dir = get_output_dir()
    path = output_dir / filename

    labels = list(values.keys())
    nums = list(values.values())

    plt.figure(figsize=(10, 6))
    plt.bar(labels, nums)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

    return path


def save_tradeoff_plot(
    x_values: Dict[str, float],
    y_values: Dict[str, float],
    xlabel: str,
    ylabel: str,
    title: str,
    filename: str,
) -> Path:
    """
    Save a scatter plot using matching model names in x_values and y_values.
    Example:
      x_values = {"mp": 0.63, "cooc": 0.64}
      y_values = {"mp": 81.9, "cooc": 80.7}
    """
    output_dir = get_output_dir()
    path = output_dir / filename

    common_keys = [k for k in x_values if k in y_values]

    plt.figure(figsize=(8, 6))

    for key in common_keys:
        x = x_values[key]
        y = y_values[key]
        plt.scatter(x, y)
        plt.annotate(key, (x, y), textcoords="offset points", xytext=(5, 5))

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

    return path


def save_line_plot(
    x: List[float],
    y: List[float],
    xlabel: str,
    ylabel: str,
    title: str,
    filename: str,
) -> Path:
    """
    Save a simple line plot.
    Useful for lambda sweep or alpha sweep.
    """
    output_dir = get_output_dir()
    path = output_dir / filename

    plt.figure(figsize=(8, 6))
    plt.plot(x, y, marker="o")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

    return path