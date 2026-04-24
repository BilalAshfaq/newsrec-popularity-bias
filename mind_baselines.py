from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset




TRAIN_BEHAVIORS = Path("<path>")
DEV_BEHAVIORS = Path("<path>")

# Parsing

def parse_behaviors_line(line: str) -> Tuple[str, str, str, List[str], List[Tuple[str, int]]]:
    """
    Returns:
        user_id, time_str, raw_history_str, history_items, impression_items
    """
    parts = line.rstrip("\n").split("\t")
    if len(parts) != 5:
        raise ValueError(f"Expected 5 columns, got {len(parts)}: {line[:200]}")

    _, user_id, time_str, history, impressions = parts

    history_items = [] if history.strip() == "" else history.strip().split()

    impression_items = []
    for token in impressions.strip().split():
        news_id, label = token.rsplit("-", 1)
        impression_items.append((news_id, int(label)))

    return user_id, time_str, history, history_items, impression_items


def parse_mind_time(time_str: str) -> datetime:
    """
    MIND time format example: 11/10/2019 11:23:45 AM
    """
    return datetime.strptime(time_str, "%m/%d/%Y %I:%M:%S %p")


# Current baselines

# Compute global popularity and co-occurrence statistics from training data
def load_train_clicks(train_path: Path) -> Tuple[Counter, Dict[str, Counter]]:
    popularity = Counter()
    cooc = defaultdict(Counter)

    with train_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            _, _, _, history_items, impression_items = parse_behaviors_line(line)

            clicked_targets = [nid for nid, lbl in impression_items if lbl == 1]

            for nid in clicked_targets:
                popularity[nid] += 1

            for h in history_items:
                for tgt in clicked_targets:
                    if h != tgt:
                        cooc[h][tgt] += 1

            if i % 50000 == 0:
                print(f"Processed {i} training lines...")

    return popularity, cooc


# Recommend items based on global popularity
def recommend_most_popular(
    candidates: List[str],
    popularity: Counter,
    k: int = 10,
) -> List[str]:
    ranked = sorted(candidates, key=lambda x: popularity[x], reverse=True)
    return ranked[:k]


# Recommend items using co-occurrence signals from user history
def recommend_cooc(
    history_items: List[str],
    candidates: List[str],
    cooc: Dict[str, Counter],
    popularity: Counter,
    k: int = 10,
) -> List[str]:
    scores = Counter()

    for h in history_items:
        if h in cooc:
            scores.update(cooc[h])

    ranked = sorted(
        candidates,
        key=lambda x: (scores[x], popularity[x]),
        reverse=True,
    )
    return ranked[:k]


# Apply popularity-aware debiasing to co-occurrence scores
def recommend_cooc_debiased(
    history_items: List[str],
    candidates: List[str],
    cooc: Dict[str, Counter],
    popularity: Counter,
    k: int = 10,
    lambda_: float = 0.05,
) -> List[str]:
    scores = Counter()

    for h in history_items:
        if h in cooc:
            scores.update(cooc[h])

    max_pop = max(popularity.values()) if popularity else 1

    ranked = sorted(
        candidates,
        key=lambda x: (
            scores[x] - lambda_ * (popularity[x] / max_pop),
            popularity[x],
        ),
        reverse=True,
    )

    return ranked[:k]

# Compute adaptive debiasing strength based on history length
def recommend_cooc_adaptive(
    history_items,
    candidates,
    cooc,
    popularity,
    k=10,
    alpha=2.0,
):
    scores = Counter()

    for h in history_items:
        if h in cooc:
            scores.update(cooc[h])

    max_pop = max(popularity.values()) if popularity else 1
    max_score = max(scores.values()) if scores else 1

    lambda_ = alpha / ((len(history_items) + 1) ** 0.5)

    ranked = sorted(
        candidates,
        key=lambda x: (
            (scores[x] / max_score) - lambda_ * (popularity[x] / max_pop),
            popularity[x],
        ),
        reverse=True,
    )

    return ranked[:k]

def get_cooc_scores(
    history_items: List[str],
    candidates: List[str],
    cooc: Dict[str, Counter],
) -> Dict[str, float]:
    """
    Return raw co-occurrence scores for each candidate.
    """
    scores = Counter()

    for h in history_items:
        if h in cooc:
            scores.update(cooc[h])

    return {cand: float(scores[cand]) for cand in candidates}


# Metrics

def mrr_at_k(preds: List[str], truth: str, k: int) -> float:
    for rank, item in enumerate(preds[:k], start=1):
        if item == truth:
            return 1.0 / rank
    return 0.0


def recall_at_k(preds: List[str], truth: str, k: int) -> float:
    return 1.0 if truth in preds[:k] else 0.0


def ndcg_at_k(preds: List[str], truth: str, k: int) -> float:
    for rank, item in enumerate(preds[:k], start=1):
        if item == truth:
            return 1.0 / math.log2(rank + 1)
    return 0.0



# SASRec utilities

def build_item_mapping(train_path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    news_ids = set()

    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            _, _, _, history_items, impression_items = parse_behaviors_line(line)

            for nid in history_items:
                news_ids.add(nid)

            for nid, _ in impression_items:
                news_ids.add(nid)

    news2idx = {nid: i + 1 for i, nid in enumerate(sorted(news_ids))}
    idx2news = {idx: nid for nid, idx in news2idx.items()}
    return news2idx, idx2news


def pad_seq(seq: List[int], max_len: int) -> List[int]:
    seq = seq[-max_len:]
    return [0] * (max_len - len(seq)) + seq


def build_user_click_sequences(
    train_path: Path,
    news2idx: Dict[str, int],
) -> List[List[int]]:
    """
    Build one chronological click sequence per user from TRAIN data.

    For each behavior line, append the clicked positive items from that impression
    in timestamp order. This gives user-level training sequences suitable for
    original SASRec-style prefix training.
    """
    user_events = defaultdict(list)

    with train_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            user_id, time_str, _, _, impression_items = parse_behaviors_line(line)
            ts = parse_mind_time(time_str)

            clicked_targets = [
                news2idx[nid]
                for nid, lbl in impression_items
                if lbl == 1 and nid in news2idx
            ]

            for tgt in clicked_targets:
                user_events[user_id].append((ts, tgt))

            if i % 50000 == 0:
                print(f"Read {i} training lines for SASRec sequences...")

    user_sequences = []
    for user_id, events in user_events.items():
        events.sort(key=lambda x: x[0])
        seq = [item_id for _, item_id in events]
        if len(seq) >= 2:
            user_sequences.append(seq)

    return user_sequences


def build_sasrec_train_examples(
    train_path: Path,
    news2idx: Dict[str, int],
    max_len: int = 20,
) -> List[Tuple[List[int], int]]:
    """
    ORIGINAL SASRec STYLE:
    From each user sequence [A,B,C,D], build:
      [A] -> B
      [A,B] -> C
      [A,B,C] -> D
    """
    user_sequences = build_user_click_sequences(train_path, news2idx)
    examples = []

    for seq in user_sequences:
        for t in range(1, len(seq)):
            prefix = seq[:t]
            target = seq[t]
            prefix = prefix[-max_len:]
            examples.append((prefix, target))

    return examples


class SASRecTrainDataset(Dataset):
    def __init__(self, examples: List[Tuple[List[int], int]], num_items: int, max_len: int = 20, num_neg: int = 20):
        self.examples = examples
        self.num_items = num_items
        self.max_len = max_len
        self.num_neg = num_neg

    def __len__(self) -> int:
        return len(self.examples)

    def sample_negatives(self, pos: int) -> List[int]:
        negs = []
        while len(negs) < self.num_neg:
            x = torch.randint(1, self.num_items + 1, (1,)).item()
            if x != pos:
                negs.append(x)
        return negs

    def __getitem__(self, idx: int):
        seq, pos = self.examples[idx]
        seq = pad_seq(seq, self.max_len)
        negs = self.sample_negatives(pos)

        return {
            "seq": torch.tensor(seq, dtype=torch.long),
            "pos": torch.tensor(pos, dtype=torch.long),
            "negs": torch.tensor(negs, dtype=torch.long),
        }


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_units: int, dropout_rate: float):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x.transpose(1, 2))
        out = self.dropout1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.dropout2(out)
        out = out.transpose(1, 2)
        return out + x


class SASRecBlock(nn.Module):
    def __init__(self, hidden_units: int, num_heads: int, dropout_rate: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_units)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_units,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(hidden_units)
        self.ffn = PointWiseFeedForward(hidden_units, dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        z = self.ln1(x)
        attn_out, _ = self.attn(
            z, z, z,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = self.ffn(self.ln2(x))
        return x


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_len: int = 20,
        hidden_units: int = 64,
        num_heads: int = 2,
        num_blocks: int = 1,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.num_items = num_items
        self.max_len = max_len
        self.hidden_units = hidden_units

        self.item_emb = nn.Embedding(num_items + 1, hidden_units, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(dropout_rate)

        self.blocks = nn.ModuleList([
            SASRecBlock(hidden_units, num_heads, dropout_rate)
            for _ in range(num_blocks)
        ])
        self.last_ln = nn.LayerNorm(hidden_units)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        device = seq.device
        batch_size, seq_len = seq.shape

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.item_emb(seq) + self.pos_emb(positions)
        x = self.emb_dropout(x)

        attn_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        key_padding_mask = (seq == 0)

        for block in self.blocks:
            x = block(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)

        x = self.last_ln(x)
        return x

    def get_session_repr(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.forward(seq)
        lengths = (seq != 0).sum(dim=1) - 1
        lengths = torch.clamp(lengths, min=0)
        batch_idx = torch.arange(seq.size(0), device=seq.device)
        h = x[batch_idx, lengths]
        return h

    def score_items(self, seq: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        h = self.get_session_repr(seq)
        item_vecs = self.item_emb(item_ids)
        scores = torch.bmm(item_vecs, h.unsqueeze(-1)).squeeze(-1)
        return scores


def sasrec_loss(model: SASRec, batch: Dict[str, torch.Tensor], device: str) -> torch.Tensor:
    seq = batch["seq"].to(device)
    pos = batch["pos"].to(device)
    negs = batch["negs"].to(device)

    h = model.get_session_repr(seq)
    pos_emb = model.item_emb(pos)
    neg_emb = model.item_emb(negs)

    pos_logits = (h * pos_emb).sum(dim=-1, keepdim=True)
    neg_logits = torch.bmm(neg_emb, h.unsqueeze(-1)).squeeze(-1)

    logits = torch.cat([pos_logits, neg_logits], dim=1)
    labels = torch.zeros(seq.size(0), dtype=torch.long, device=device)

    loss = F.cross_entropy(logits, labels)
    return loss


def recommend_sasrec(
    history_items: List[str],
    candidates: List[str],
    model: SASRec,
    news2idx: Dict[str, int],
    k: int = 10,
    max_len: int = 20,
    device: str = "cpu",
) -> List[str]:
    hist_ids = [news2idx[x] for x in history_items if x in news2idx]
    cand_pairs = [(nid, news2idx[nid]) for nid in candidates if nid in news2idx]

    if len(cand_pairs) == 0:
        return candidates[:k]

    seq = torch.tensor([pad_seq(hist_ids, max_len)], dtype=torch.long, device=device)
    cand_ids = torch.tensor([[idx for _, idx in cand_pairs]], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        scores = model.score_items(seq, cand_ids).squeeze(0).cpu().tolist()

    ranked = sorted(
        zip([nid for nid, _ in cand_pairs], scores),
        key=lambda x: x[1],
        reverse=True,
    )

    ranked_news = [nid for nid, _ in ranked]
    unseen = [nid for nid in candidates if nid not in news2idx]
    ranked_news.extend(unseen)

    return ranked_news[:k]

def get_sasrec_scores(
    history_items: List[str],
    candidates: List[str],
    model: SASRec,
    news2idx: Dict[str, int],
    max_len: int = 20,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Return raw SASRec scores for each candidate.
    Unseen candidate items get a very low score.
    """
    hist_ids = [news2idx[x] for x in history_items if x in news2idx]
    cand_pairs = [(nid, news2idx[nid]) for nid in candidates if nid in news2idx]

    if len(cand_pairs) == 0:
        return {cand: -1e9 for cand in candidates}

    seq = torch.tensor([pad_seq(hist_ids, max_len)], dtype=torch.long, device=device)
    cand_ids = torch.tensor([[idx for _, idx in cand_pairs]], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        score_list = model.score_items(seq, cand_ids).squeeze(0).cpu().tolist()

    out = {nid: score for (nid, _), score in zip(cand_pairs, score_list)}

    # assign very small score to unseen items
    for cand in candidates:
        if cand not in out:
            out[cand] = -1e9

    return out


def minmax_normalize_dict(score_dict: Dict[str, float]) -> Dict[str, float]:
    """
    Min-max normalize dictionary values into [0, 1].
    If all values are the same, return 0.0 for all items.
    """
    values = list(score_dict.values())
    if len(values) == 0:
        return {}

    min_v = min(values)
    max_v = max(values)

    if max_v - min_v < 1e-12:
        return {k: 0.0 for k in score_dict}

    return {k: (v - min_v) / (max_v - min_v) for k, v in score_dict.items()}


def recommend_sasrec_debiased(
    history_items: List[str],
    candidates: List[str],
    model: SASRec,
    news2idx: Dict[str, int],
    popularity: Counter,
    k: int = 10,
    max_len: int = 20,
    device: str = "cpu",
    lambda_: float = 0.05,
) -> List[str]:
    hist_ids = [news2idx[x] for x in history_items if x in news2idx]
    cand_pairs = [(nid, news2idx[nid]) for nid in candidates if nid in news2idx]

    if len(cand_pairs) == 0:
        return candidates[:k]

    seq = torch.tensor([pad_seq(hist_ids, max_len)], dtype=torch.long, device=device)
    cand_ids = torch.tensor([[idx for _, idx in cand_pairs]], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        scores = model.score_items(seq, cand_ids).squeeze(0).cpu().tolist()

    max_pop = max(popularity.values()) if popularity else 1

    adjusted = []
    for (nid, _), score in zip(cand_pairs, scores):
        pop_pen = popularity[nid] / max_pop
        adjusted.append((nid, score - lambda_ * pop_pen))

    ranked = sorted(adjusted, key=lambda x: x[1], reverse=True)
    ranked_news = [nid for nid, _ in ranked]

    unseen = [nid for nid in candidates if nid not in news2idx]
    ranked_news.extend(unseen)

    return ranked_news[:k]

def recommend_hybrid(
    history_items: List[str],
    candidates: List[str],
    cooc: Dict[str, Counter],
    popularity: Counter,
    model: SASRec,
    news2idx: Dict[str, int],
    k: int = 10,
    max_len: int = 20,
    device: str = "cpu",
    beta: float = 0.5,
    lambda_: float = 0.05,
) -> List[str]:
    """
    Hybrid model:
        score(i) = beta * norm_sasrec(i)
                   + (1 - beta) * norm_cooc(i)
                   - lambda * norm_popularity(i)

    where:
    - norm_sasrec(i) is normalized SASRec score
    - norm_cooc(i) is normalized co-occurrence score
    - norm_popularity(i) is normalized training popularity
    """
    cooc_scores = get_cooc_scores(history_items, candidates, cooc)
    sasrec_scores = get_sasrec_scores(
        history_items=history_items,
        candidates=candidates,
        model=model,
        news2idx=news2idx,
        max_len=max_len,
        device=device,
    )

    norm_cooc = minmax_normalize_dict(cooc_scores)
    norm_sas = minmax_normalize_dict(sasrec_scores)

    max_pop = max(popularity.values()) if popularity else 1

    final_scores = {}
    for cand in candidates:
        pop_term = popularity[cand] / max_pop
        final_scores[cand] = (
            beta * norm_sas.get(cand, 0.0)
            + (1.0 - beta) * norm_cooc.get(cand, 0.0)
            - lambda_ * pop_term
        )

    ranked = sorted(candidates, key=lambda x: final_scores[x], reverse=True)
    return ranked[:k]