# QQP inspection (week 1)

Produced by `uv run python scripts/inspect_qqp.py`. Raw numbers: [qqp_stats.json](qqp_stats.json).

## Source

- The original Quora URL (`qim.fb.com/quora_duplicate_questions.tsv`) no longer resolves. We use the GLUE copy: `https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip`, sha256 `40e7c862c04eb26ee04b67fd900e76c45c6ba8e6d8fab4f8f1f8072a1a3fbae0` (pinned in `src/kura/datasets/qqp.py`, checked before every use).
- Labeled pairs come from `train.tsv` + `dev.tsv`: **404,276 pairs**. `test.tsv` has no labels and is not used.
- The data lives in `data/` (gitignored). Only aggregate statistics are committed.

## License: unresolved

- Quora's release page (`quoradata.quora.com/First-Quora-Dataset-Release-Question-Pairs`) returns 403 to automated fetches. GLUE's FAQ and Kaggle's rules page render only with JavaScript.
- The Hugging Face GLUE card lists the license as "other" and points users to each source dataset's original license.
- **Action for Jude:** read Quora's terms in a browser before publishing anything that contains question text, such as the hand-checked sample or example false hits in the write-up. Until then we publish only aggregate numbers and pair IDs.

## Findings

| | Value |
|---|---|
| Pairs | 404,276 |
| Duplicate rate | 36.9% |
| Distinct question IDs | 537,916 |
| Distinct question texts | 537,346 (570 texts appear under more than one ID) |
| Empty questions, identical-text pairs, repeated ID pairs, conflicting labels | 0, 0, 0, 0 |
| Pairs identical except for case or whitespace | 20 |
| Question length, words: p5 / p50 / p95 / p99 / max | 5 / 10 / 23 / 31 / 237 |
| Questions that appear in more than one pair | 111,774 (max 157 pairs for one question) |
| Connected components of the question graph | 200,800; largest holds 3.8% of pairs; 38.7% of pairs are isolated |
| Pairs whose numbers differ (both sides contain digits) | 15,765, of which 22.7% are labeled duplicate |
| Pairs with negation on one side only (not, no, never, without, n't) | 33,486, of which 18.5% are labeled duplicate |

## What this means for Kura

1. **A random pair-level split leaks.** 111,774 questions appear in more than one pair, so a random split puts the same question in both the tuning set and the held-out set, which overstates held-out performance. **Recommendation for week 3:** split by connected component, with nodes keyed by normalized question text rather than qid, since 570 texts have several qids. The largest component holds only 3.8% of pairs, so a component-level split stays balanced.
2. **The duplicate rate is not a traffic rate.** 36.9% duplicates is a property of how Quora sampled pairs. The pairwise false-hit rate depends on this mix, so it is the tuning target and is reported as such. In-gateway false hits are measured separately on generated workloads (push-back #5 in the week 1 plan).
3. **Many negatives are easy.** In the fixed-seed sample, most non-duplicates are unrelated questions that no reasonable threshold would match. Only hard negatives near the threshold affect the false-hit rate, so the effective sample size near the shipped threshold is much smaller than 404k. Report the interval, not just the point estimate.
4. **The labels are a loose proxy for an acceptable answer.** Two pairs from the duplicate sample:
   - Pair 47881: the second question adds a follow-up ("If I can't, how can I put in my contact number?"), so an answer to the first doesn't fully answer it.
   - Pair 147660: "TOEFL" vs "TOEFL or IELTS".

   This is exactly what the hand-checked sample measures. It should oversample pairs near the candidate threshold.
5. **QQP does contain the near-miss categories.** Number-mismatch and negation-mismatch pairs are mostly labeled non-duplicate (77% and 82%). This is good: tuning on QQP penalizes those false hits. The heuristics are crude (they catch "no" in "no idea"), so these numbers are only indicative.
6. **The questions are short.** The median is 10 words. Real LLM prompts are often longer, so a threshold tuned on QQP may not transfer. This belongs in the write-up's limitations.

## Effect on the correctness target

Nothing here argues for changing the proposed target: 95% CI upper bound on held-out false-hit rate ≤ 5%. Finding 3 means the interval will be wider than the raw pair count suggests. That is reported, not a reason to loosen the target. **Proposed: confirm the target as written.** Jude decides.
