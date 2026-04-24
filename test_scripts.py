from collections import Counter
from mind_baselines import DEV_BEHAVIORS, parse_behaviors_line

hist_lens = Counter()

with DEV_BEHAVIORS.open("r", encoding="utf-8") as f:
    for line in f:
        _, _, _, history_items, impression_items = parse_behaviors_line(line)
        positives = [nid for nid, lbl in impression_items if lbl == 1]
        if len(positives) != 1:
            continue
        hist_lens[len(history_items)] += 1

print(hist_lens.most_common(20))