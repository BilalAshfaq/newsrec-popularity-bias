from __future__ import annotations

import argparse
import torch

from mind_baselines import (
    DEV_BEHAVIORS,
    TRAIN_BEHAVIORS,
    load_train_clicks,
    parse_behaviors_line,
    recommend_most_popular,
    recommend_cooc,
    recommend_cooc_debiased,
    recommend_sasrec,
    recommend_sasrec_debiased,
    recommend_cooc_adaptive,
    recommend_hybrid,
    SASRec,
)

from utils import (
    save_popularity_json,
    append_popularity_csv,
    save_bar_plot,
    save_tradeoff_plot,
)


MODEL_PATH = "sasrec_mind_small_r.pt"


def load_sasrec_checkpoint(model_path: str, device: str = "cpu"):
    checkpoint = torch.load(model_path, map_location=device)

    config = checkpoint["config"]
    model = SASRec(
        num_items=config["num_items"],
        max_len=config["max_len"],
        hidden_units=config["hidden_units"],
        num_heads=config["num_heads"],
        num_blocks=config["num_blocks"],
        dropout_rate=config["dropout_rate"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    news2idx = checkpoint["news2idx"]
    idx2news = checkpoint["idx2news"]
    return model, news2idx, idx2news, config

# Compute average popularity of recommended items for each model
def avg_popularity_selected(model_name: str = "all", k: int = 10, device: str = "cpu"):
    popularity, cooc = load_train_clicks(TRAIN_BEHAVIORS)

    need_sasrec = model_name in {"sasrec", "sasrec_debiased", "hybrid", "all"}

    model = None
    news2idx = None
    idx2news = None
    max_len = None

    if need_sasrec:
        model, news2idx, idx2news, config = load_sasrec_checkpoint(MODEL_PATH, device=device)
        max_len = config["max_len"]

    mp_pop_sum = 0.0
    co_pop_sum = 0.0
    deb_pop_sum = 0.0
    adp_pop_sum = 0.0
    sas_pop_sum = 0.0
    sasd_pop_sum = 0.0
    hyb_pop_sum = 0.0
    count = 0

    with DEV_BEHAVIORS.open("r", encoding="utf-8") as f:
        for line in f:
            _, _, _, history_items, impression_items = parse_behaviors_line(line)
            candidates = [nid for nid, _ in impression_items]

            if model_name in {"mp", "all"}:
                mp_preds = recommend_most_popular(candidates, popularity, k=k)
                mp_pop_sum += sum(popularity[x] for x in mp_preds) / len(mp_preds)

            if model_name in {"cooc", "all"}:
                co_preds = recommend_cooc(history_items, candidates, cooc, popularity, k=k)
                co_pop_sum += sum(popularity[x] for x in co_preds) / len(co_preds)

            if model_name in {"cooc_debiased", "all"}:
                deb_preds = recommend_cooc_debiased(history_items, candidates, cooc, popularity, k=k)
                deb_pop_sum += sum(popularity[x] for x in deb_preds) / len(deb_preds)

            if model_name in {"cooc_adaptive", "all"}:
                adp_preds = recommend_cooc_adaptive(
                    history_items=history_items,
                    candidates=candidates,
                    cooc=cooc,
                    popularity=popularity,
                    k=k,
                    alpha=0.5,
                )
                adp_pop_sum += sum(popularity[x] for x in adp_preds) / len(adp_preds)

            if model_name in {"sasrec", "all"}:
                sas_preds = recommend_sasrec(
                    history_items=history_items,
                    candidates=candidates,
                    model=model,
                    news2idx=news2idx,
                    k=k,
                    max_len=max_len,
                    device=device,
                )
                sas_pop_sum += sum(popularity[x] for x in sas_preds) / len(sas_preds)

            if model_name in {"sasrec_debiased", "all"}:
                sasd_preds = recommend_sasrec_debiased(
                    history_items=history_items,
                    candidates=candidates,
                    model=model,
                    news2idx=news2idx,
                    popularity=popularity,
                    k=k,
                    max_len=max_len,
                    device=device,
                    lambda_=0.05,
                )
                sasd_pop_sum += sum(popularity[x] for x in sasd_preds) / len(sasd_preds)

            if model_name in {"hybrid", "all"}:
                hyb_preds = recommend_hybrid(
                    history_items=history_items,
                    candidates=candidates,
                    cooc=cooc,
                    popularity=popularity,
                    model=model,
                    news2idx=news2idx,
                    k=k,
                    max_len=max_len,
                    device=device,
                    beta=0.5,
                    lambda_=0.05,
                )
                hyb_pop_sum += sum(popularity[x] for x in hyb_preds) / len(hyb_preds)

            count += 1

    print("Average training-click popularity of top-k recommendations")

    if model_name in {"mp", "all"}:
        print(f"Most Popular:           {mp_pop_sum / count:.2f}")

    if model_name in {"cooc", "all"}:
        print(f"Session Co-occurrence:  {co_pop_sum / count:.2f}")

    if model_name in {"cooc_debiased", "all"}:
        print(f"Debiased Co-occurrence: {deb_pop_sum / count:.2f}")

    if model_name in {"cooc_adaptive", "all"}:
        print(f"Adaptive Co-occurrence: {adp_pop_sum / count:.2f}")

    if model_name in {"sasrec", "all"}:
        print(f"SASRec:                 {sas_pop_sum / count:.2f}")

    if model_name in {"sasrec_debiased", "all"}:
        print(f"Debiased SASRec:        {sasd_pop_sum / count:.2f}")

    if model_name in {"hybrid", "all"}:
        print(f"Hybrid Cooc + SASRec:   {hyb_pop_sum / count:.2f}")

    # ---------------------------------------------------------
    # Save popularity results to files and create plots
    # ---------------------------------------------------------
    popularity_results = {}

    if model_name in {"mp", "all"}:
        popularity_results["Most Popular"] = mp_pop_sum / count

    if model_name in {"cooc", "all"}:
        popularity_results["Session Co-occurrence"] = co_pop_sum / count

    if model_name in {"cooc_debiased", "all"}:
        popularity_results["Debiased Co-occurrence"] = deb_pop_sum / count

    if model_name in {"cooc_adaptive", "all"}:
        popularity_results["Adaptive Co-occurrence"] = adp_pop_sum / count

    if model_name in {"sasrec", "all"}:
        popularity_results["SASRec"] = sas_pop_sum / count

    if model_name in {"sasrec_debiased", "all"}:
        popularity_results["Debiased SASRec"] = sasd_pop_sum / count

    if model_name in {"hybrid", "all"}:
        popularity_results["Hybrid Cooc + SASRec"] = hyb_pop_sum / count

    # Save one combined JSON
    save_popularity_json(
        popularity_results,
        filename=f"popularity_{model_name}.json",
    )

    # Append one CSV row per model
    for name, value in popularity_results.items():
        safe_name = name.lower().replace(" ", "_").replace("+", "plus")
        append_popularity_csv(
            model_name=safe_name,
            avg_popularity=value,
        )

    # Save bar plot
    save_bar_plot(
        values=popularity_results,
        title="Average Popularity of Top-k Recommendations",
        ylabel="Average Popularity",
        filename="avg_popularity_bar.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["mp", "cooc", "cooc_debiased", "cooc_adaptive", "sasrec", "sasrec_debiased", "hybrid", "all"],
        help="Which baseline to analyze",
    )
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Running model: {args.model}")

    avg_popularity_selected(model_name=args.model, k=args.k, device=device)