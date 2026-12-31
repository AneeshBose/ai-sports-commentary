"""Lightweight evaluation utilities for the Sports Commentator project (CS05).

Two kinds of numbers are reported at the end of a run:

* **Latency** - mean seconds per commentary line and per LLM stage.
* **Reference overlap** (optional, needs ``--reference``) - unigram precision /
  recall / F1 and ROUGE-L F-score between the generated commentary and a
  human-written transcript. These lexical scores are only a rough proxy for
  quality (good commentary can use different words) and are reported as such.
"""

import re
from typing import Dict, List


def tokenize(text: str) -> List[str]:
    """Lower-case word tokenizer (letters, digits and apostrophes)."""
    return re.findall(r"[a-z0-9']+", text.lower())


def lcs_length(a: List[str], b: List[str]) -> int:
    """Length of the longest common subsequence (O(len(a)*len(b)) DP)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def overlap_scores(generated: str, reference: str) -> Dict[str, float]:
    """Compare generated and reference text.

    Returns:
        Dict with ``unigram_precision``, ``unigram_recall``, ``unigram_f1`` and
        ``rouge_l_f1`` (all in 0..1).
    """
    gen, ref = tokenize(generated), tokenize(reference)
    if not gen or not ref:
        return {"unigram_precision": 0.0, "unigram_recall": 0.0,
                "unigram_f1": 0.0, "rouge_l_f1": 0.0}
    ref_counts: Dict[str, int] = {}
    for w in ref:
        ref_counts[w] = ref_counts.get(w, 0) + 1
    hit = 0
    for w in gen:
        if ref_counts.get(w, 0) > 0:
            ref_counts[w] -= 1
            hit += 1
    p, r = hit / len(gen), hit / len(ref)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    lcs = lcs_length(gen, ref)
    lp, lr = lcs / len(gen), lcs / len(ref)
    rouge_l = 2 * lp * lr / (lp + lr) if lp + lr else 0.0
    return {"unigram_precision": p, "unigram_recall": r,
            "unigram_f1": f1, "rouge_l_f1": rouge_l}


def mean(values: List[float]) -> float:
    """Arithmetic mean (0.0 for an empty list)."""
    return sum(values) / len(values) if values else 0.0
