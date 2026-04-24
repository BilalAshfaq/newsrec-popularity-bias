from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import get_output_dir, save_tradeoff_plot


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# Generate accuracy vs popularity trade-off plot from saved results
def make_tradeoff_plot(
    metrics_file: str = "eval_all_metrics.json",
    popularity_file: str = "popularity_all.json",
    k: int = 10,
):
    output_dir = get_output_dir()

    metrics_path = output_dir / metrics_file
    popularity_path = output_dir / popularity_file

    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    if not popularity_path.exists():
        raise FileNotFoundError(f"Popularity file not found: {popularity_path}")

    metrics_payload = load_json(metrics_path)
    popularity_payload = load_json(popularity_path)

    metrics_results = metrics_payload["results"]
    popularity_results = popularity_payload["results"]

    recall_key = f"Recall@{k}"

    recall_values = {}
    for model_name, metric_dict in metrics_results.items():
        if recall_key in metric_dict:
            recall_values[model_name] = metric_dict[recall_key]

    avg_pop_values = {}
    for model_name, value in popularity_results.items():
        avg_pop_values[model_name] = value

    save_path = save_tradeoff_plot(
        x_values=recall_values,
        y_values=avg_pop_values,
        xlabel=f"Recall@{k}",
        ylabel="Average Popularity of Top-k Recommendations",
        title=f"Accuracy vs Popularity Trade-off (k={k})",
        filename=f"tradeoff_recall_at_{k}_vs_popularity.png",
    )

    print(f"Saved trade-off plot to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_file", type=str, default="eval_all_metrics.json")
    parser.add_argument("--popularity_file", type=str, default="popularity_all.json")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    make_tradeoff_plot(
        metrics_file=args.metrics_file,
        popularity_file=args.popularity_file,
        k=args.k,
    )