from __future__ import annotations

import argparse
import torch

from mind_baselines import (
    DEV_BEHAVIORS,
    TRAIN_BEHAVIORS,
    parse_behaviors_line,
    load_train_clicks,
    recommend_most_popular,
    recommend_cooc,
    recommend_cooc_debiased,
    recommend_sasrec,
    recommend_sasrec_debiased,
    recommend_cooc_adaptive,
    recommend_hybrid,
    mrr_at_k,
    recall_at_k,
    ndcg_at_k,
    SASRec,
)

from utils import (
    save_all_metrics_json,
    save_metrics_txt,
    append_metrics_csv,
    save_bar_plot,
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


def print_metrics(name: str, mrr: float, recall: float, ndcg: float, k: int, total: int):
    print(name)
    print(f"MRR@{k}:    {mrr / total:.6f}")
    print(f"Recall@{k}: {recall / total:.6f}")
    print(f"nDCG@{k}:   {ndcg / total:.6f}\n")


# Evaluate selected models on validation set and compute ranking metrics
def evaluate_selected(model_name: str = "all", k: int = 10, device: str = "cpu"):
    print("Loading training popularity/co-occurrence...")
    popularity, cooc = load_train_clicks(TRAIN_BEHAVIORS)

    need_sasrec = model_name in {"sasrec", "sasrec_debiased", "hybrid", "all"}

    model = None
    news2idx = None
    idx2news = None
    max_len = None

    if need_sasrec:
        print("Loading SASRec checkpoint...")
        model, news2idx, idx2news, config = load_sasrec_checkpoint(MODEL_PATH, device=device)
        max_len = config["max_len"]

    mp_mrr = mp_recall = mp_ndcg = 0.0
    co_mrr = co_recall = co_ndcg = 0.0
    deb_mrr = deb_recall = deb_ndcg = 0.0
    adp_mrr = adp_recall = adp_ndcg = 0.0
    sas_mrr = sas_recall = sas_ndcg = 0.0
    sasd_mrr = sasd_recall = sasd_ndcg = 0.0
    hyb_mrr = hyb_recall = hyb_ndcg = 0.0

    total = 0

    with DEV_BEHAVIORS.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            _, _, _, history_items, impression_items = parse_behaviors_line(line)

            candidates = [nid for nid, _ in impression_items]
            positives = [nid for nid, lbl in impression_items if lbl == 1]

            if len(positives) != 1:
                continue

            truth = positives[0]

            if model_name in {"mp", "all"}:
                mp_preds = recommend_most_popular(candidates, popularity, k=k)
                mp_mrr += mrr_at_k(mp_preds, truth, k)
                mp_recall += recall_at_k(mp_preds, truth, k)
                mp_ndcg += ndcg_at_k(mp_preds, truth, k)

            if model_name in {"cooc", "all"}:
                co_preds = recommend_cooc(history_items, candidates, cooc, popularity, k=k)
                co_mrr += mrr_at_k(co_preds, truth, k)
                co_recall += recall_at_k(co_preds, truth, k)
                co_ndcg += ndcg_at_k(co_preds, truth, k)

            if model_name in {"cooc_debiased", "all"}:
                deb_preds = recommend_cooc_debiased(history_items, candidates, cooc, popularity, k=k)
                deb_mrr += mrr_at_k(deb_preds, truth, k)
                deb_recall += recall_at_k(deb_preds, truth, k)
                deb_ndcg += ndcg_at_k(deb_preds, truth, k)

            if model_name in {"cooc_adaptive", "all"}:
                adp_preds = recommend_cooc_adaptive(
                    history_items=history_items,
                    candidates=candidates,
                    cooc=cooc,
                    popularity=popularity,
                    k=k,
                    alpha=0.5,
                )
                adp_mrr += mrr_at_k(adp_preds, truth, k)
                adp_recall += recall_at_k(adp_preds, truth, k)
                adp_ndcg += ndcg_at_k(adp_preds, truth, k)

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
                sas_mrr += mrr_at_k(sas_preds, truth, k)
                sas_recall += recall_at_k(sas_preds, truth, k)
                sas_ndcg += ndcg_at_k(sas_preds, truth, k)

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
                sasd_mrr += mrr_at_k(sasd_preds, truth, k)
                sasd_recall += recall_at_k(sasd_preds, truth, k)
                sasd_ndcg += ndcg_at_k(sasd_preds, truth, k)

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
                hyb_mrr += mrr_at_k(hyb_preds, truth, k)
                hyb_recall += recall_at_k(hyb_preds, truth, k)
                hyb_ndcg += ndcg_at_k(hyb_preds, truth, k)

            total += 1

            if i % 20000 == 0:
                print(f"Evaluated {i} dev lines...")

    print(f"\nTotal evaluated impressions: {total}\n")

    if model_name in {"mp", "all"}:
        print_metrics("Most Popular baseline", mp_mrr, mp_recall, mp_ndcg, k, total)

    if model_name in {"cooc", "all"}:
        print_metrics("Session Co-occurrence baseline", co_mrr, co_recall, co_ndcg, k, total)

    if model_name in {"cooc_debiased", "all"}:
        print_metrics("Debiased Co-occurrence baseline", deb_mrr, deb_recall, deb_ndcg, k, total)

    if model_name in {"cooc_adaptive", "all"}:
        print_metrics("Adaptive Co-occurrence baseline", adp_mrr, adp_recall, adp_ndcg, k, total)

    if model_name in {"sasrec", "all"}:
        print_metrics("SASRec baseline", sas_mrr, sas_recall, sas_ndcg, k, total)

    if model_name in {"sasrec_debiased", "all"}:
        print_metrics("Debiased SASRec baseline", sasd_mrr, sasd_recall, sasd_ndcg, k, total)

    if model_name in {"hybrid", "all"}:
        print_metrics("Hybrid Cooc + SASRec model", hyb_mrr, hyb_recall, hyb_ndcg, k, total)

    # ---------------------------------------------------------
    # Save results to files and create plots
    # ---------------------------------------------------------
    all_results = {}

    if model_name in {"mp", "all"}:
        all_results["Most Popular"] = {
            f"MRR@{k}": mp_mrr / total,
            f"Recall@{k}": mp_recall / total,
            f"nDCG@{k}": mp_ndcg / total,
        }

    if model_name in {"cooc", "all"}:
        all_results["Session Co-occurrence"] = {
            f"MRR@{k}": co_mrr / total,
            f"Recall@{k}": co_recall / total,
            f"nDCG@{k}": co_ndcg / total,
        }

    if model_name in {"cooc_debiased", "all"}:
        all_results["Debiased Co-occurrence"] = {
            f"MRR@{k}": deb_mrr / total,
            f"Recall@{k}": deb_recall / total,
            f"nDCG@{k}": deb_ndcg / total,
        }

    if model_name in {"cooc_adaptive", "all"}:
        all_results["Adaptive Co-occurrence"] = {
            f"MRR@{k}": adp_mrr / total,
            f"Recall@{k}": adp_recall / total,
            f"nDCG@{k}": adp_ndcg / total,
        }

    if model_name in {"sasrec", "all"}:
        all_results["SASRec"] = {
            f"MRR@{k}": sas_mrr / total,
            f"Recall@{k}": sas_recall / total,
            f"nDCG@{k}": sas_ndcg / total,
        }

    if model_name in {"sasrec_debiased", "all"}:
        all_results["Debiased SASRec"] = {
            f"MRR@{k}": sasd_mrr / total,
            f"Recall@{k}": sasd_recall / total,
            f"nDCG@{k}": sasd_ndcg / total,
        }

    if model_name in {"hybrid", "all"}:
        all_results["Hybrid Cooc + SASRec"] = {
            f"MRR@{k}": hyb_mrr / total,
            f"Recall@{k}": hyb_recall / total,
            f"nDCG@{k}": hyb_ndcg / total,
        }

    # Save one combined JSON
    save_all_metrics_json(all_results, filename=f"eval_{model_name}_metrics.json")

    # Save one TXT file per model and append one CSV row per model
    for name, metrics in all_results.items():
        safe_name = name.lower().replace(" ", "_").replace("+", "plus")
        save_metrics_txt(
            model_name=safe_name,
            metrics=metrics,
            filename=f"{safe_name}_metrics.txt",
        )
        append_metrics_csv(
            model_name=safe_name,
            metrics=metrics,
        )

    # Save bar plots
    recall_key = f"Recall@{k}"
    mrr_key = f"MRR@{k}"
    ndcg_key = f"nDCG@{k}"

    save_bar_plot(
        values={name: vals[recall_key] for name, vals in all_results.items()},
        title=f"Recall@{k} by Model",
        ylabel=f"Recall@{k}",
        filename=f"recall_at_{k}_bar.png",
    )

    save_bar_plot(
        values={name: vals[mrr_key] for name, vals in all_results.items()},
        title=f"MRR@{k} by Model",
        ylabel=f"MRR@{k}",
        filename=f"mrr_at_{k}_bar.png",
    )

    save_bar_plot(
        values={name: vals[ndcg_key] for name, vals in all_results.items()},
        title=f"nDCG@{k} by Model",
        ylabel=f"nDCG@{k}",
        filename=f"ndcg_at_{k}_bar.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["mp", "cooc", "cooc_debiased", "cooc_adaptive", "sasrec", "sasrec_debiased", "hybrid", "all"],
        help="Which baseline to evaluate",
    )
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Running model: {args.model}")

    evaluate_selected(model_name=args.model, k=args.k, device=device)