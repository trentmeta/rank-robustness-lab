# Rank Robustness Lab
A reproducible AI benchmark study by [Trent (@trentmeta)](https://github.com/trentmeta), with AI assistance.

**Full MMMU result:** Across all six test disciplines and 11 eligible model rows, GPT-4V stayed first but **6 of 10 adjacent model pairs could reverse** under the declared category-weight policy. Moving just 3 percentage points of weight from Art & Design to Humanities & Social Science flips one pair, even after accounting for score rounding. [Read the scope and proof](#full-discipline-follow-up-the-winner-held-the-middle-moved).

```sh
python3 full_table.py
```

**Earlier three-subject result:** In a five-model, three-subject slice of MMLU-Pro, GPT-4o stayed first under **every** weighting that gave each subject 20%–50%. From equal weights, a strict loss of first place required moving **more than 23/90 (25.56 percentage points)** of total weight. Allowing each printed score to vary by ±0.05 percentage points, a reversal guaranteed against that display rounding required **more than 4/15 (26.67 points)**. These are exact continuous thresholds for this case's first-place question, not thresholds for the complete leaderboard. Grid results are independently recorded below.

A follow-up on a second published benchmark, MMMU, supplies the contrast: within the same balanced weight box, two winners are possible. An integer-count reconstruction certifies both witness winners under the table's micro-accuracy convention. See the follow-up below.

## Replay

Python 3.10+, no packages, network, model calls, or GPU.

```sh
python3 ranklab.py cases/*.json
python3 certificate.py
python3 count_certificate.py
python3 -m unittest discover -v
```

Recorded outputs: results.json, continuous-certificate.json, test-output.txt.
Inputs specify a complete score matrix as exact decimal/fraction strings, two or three subjects, one focal model, a grid denominator and optional lower/upper bound in units of 1/denominator. Baseline defaults to equal weights. The score-radius box is an explicit conservative display-precision model, not statistical uncertainty. Output shows strict competition ranks (1 + rivals strictly above; tied models share rank), nearest witness weights, and the weight moved as half the L1 distance from baseline.

## Start with the falsification

Focal scores (0.6, 0.6); rivals (1, 0) and (0, 1). Under common weights (w, 1−w), the first rival wins against the focal model only when w > 0.6 and the second only when w < 0.4. The two rivals each can beat it alone; they cannot both do so at the same weights. The pairwise shortcut predicts a possible rank 3, but exact worst rank is **2**. One rival can't overcount joint outrankers, and one category fixes all weights, so two rivals and two categories are minimal.

The reverse shortcut fails as well: replace focal scores with (0.45, 0.45). Neither rival beats it at every weight, but at least one always does. The bound 1 does not mean first place is attainable. Exact best rank is **2**.

A general sanity bound for an unrestricted d-category simplex: if M competitors each can outrank separately, each does so at some vertex because the score difference is linear. Thus the sum of the d vertex outranker counts is at least M, and the maximum jointly attainable count is at least ceil(M/d), both continuously and on any grid containing all vertices. The factor d is tight: use a focal model constant strictly between 1/2 and 1, and one rival per category scoring 1 only on that category. This serves as a check, not an assertion of novelty. Evaluating only vertices still misses some rank extrema.

## Published case

Wang et al., *MMLU-Pro*, [NeurIPS 2024 Table 2, PDF p. 6](https://papers.neurips.cc/paper_files/paper/2024/file/ad236edc564f3e3156e1b2feafb99a24-Paper-Datasets_and_Benchmarks_Track.pdf#page=6); [arXiv v6 §5](https://arxiv.org/html/2406.01574v6#S5). Transcribed Math, Law and Psychology for GPT-4o, Claude 3 Opus, GPT-4 Turbo, Claude 3 Sonnet and Llama 3 70B Instruct. All five use the listed five-shot CoT setting. The three-subject, five-model subset is an illustrative design choice, not a representative sample or a reproduction of the official 14-subject ranking. The balanced 20%–50% box is a declared stress scenario, not a measured user preference.

- Unrestricted 1/300 grid: **45,451** weight vectors; GPT-4o led at 39,557 and Opus at 5,894, with no first-place ties. These are enumerated cases, not probabilities. GPT-4o's strict rank ranged from 1 to 3 on that grid.
- Balanced grid: **5,986** weights, GPT-4o first throughout even with the display-precision box. The exact continuous certificate shows the smallest printed-score margin over any rival is **0.92 points**, or **0.82 points** after allowing both models' scores to move by ±0.05. There is no reversal in that box.
- Closest grid reversal from equal weights: Math 23/300, Law 59/100, Psychology 1/3. The closest rounding-robust grid loss moves 27/100 of total weight. These are finite grid witnesses; the continuous values below refine the first-place distance only.

### Why the continuous threshold is exact

Against Opus, the GPT-4o margin in tenths of a percentage point is 65·Math − 25·Law + 29·Psychology. At equal weights it is 23. Moving one unit of weight can reduce the margin by at most 90, the difference between the largest and smallest coefficient. Moving 23/90 from Math to Law reaches a tie exactly and a tiny further permitted move makes Opus strictly ahead. The other rivals require more movement by the same bound. For a loss that survives all ±0.05 rounding perturbations, the Opus margin must be strictly below −1 in these units; replace 23 with 24. Certificate.py calculates rational witnesses and checks the other rivals. To minimize a linear margin on the balanced box, allocate the discretionary mass to the smallest margin coefficients first up to their caps.

This is not a claim about model quality outside the chosen table, uncertainty in the underlying observations, or statistical significance. It neither finds a bug in the paper nor proves that the publisher's weighting should change.

## Prior work and credit

Exact best/worst ranking across shared compatible weights is established; see [Extreme Ranking Analysis](https://doi.org/10.1016/j.omega.2011.09.003), [MaxRank](https://www.vldb.org/pvldb/vol8/p1554-Mouratidis.pdf), and [Uncertain Top-k](https://www.vldb.org/pvldb/vol11/p866-mouratidis.pdf). [SMAA-2](https://pubsonline.informs.org/doi/10.1287/opre.49.3.444.11220) additionally uses distributions over weights; grid proportions here have no such interpretation. For benchmark sensitivity context see [When Benchmarks Are Targets](https://aclanthology.org/2024.acl-long.744.pdf). This draft contributes a dependency-free replay, exact named examples and policy-distance certificates applied to a public table, not a new general rank algorithm.

Project direction and review: Trent (@trentmeta). AI assistance: source checking, derivation, separate enumeration, code and tests. Credit Wang et al. for the score table and prior authors for ranking methods. No original article, images, or upstream code bundled. No posting, GitHub changes or author contact. Next research gate: prespecify a category-weight perturbation model on the full benchmark, then test against a second dataset without choosing categories to get a rank flip.

## Independent follow-up: a balanced reversal in MMMU

Yue et al., [MMMU, CVPR 2024 Table 2, PDF p. 6](https://openaccess.thecvf.com/content/CVPR2024/papers/Yue_MMMU_A_Massive_Multi-discipline_Multimodal_Understanding_and_Reasoning_Benchmark_for_CVPR_2024_paper.pdf#page=6) and Evaluation section. For a second source, the independent reader selected the first three test-discipline columns in print order (Art & Design, Business, Science) and the first four unstarred text-plus-image rows (OpenFlamingo2-9B, Kosmos2, Adept Fuyu-8B, MiniGPT4-Vicuna-13B). Starred rows were omitted rather than mixing externally supplied scores into this four-row comparison. Question denominators: 1,163 / 1,428 / 2,426. The same 20%–50% per-discipline constraint was carried over from the first benchmark. This is a deterministic second case, not a prospectively registered sample of all benchmarks.

- Main 1/300 grid: 5,986 balanced vectors. MiniGPT4 led strictly at 5,916, OpenFlamingo at 69, and one vector tied. An independent 1/100 grid check found 685 and 11 respectively out of 696, no ties.
- At weights **50/20/30**, OpenFlamingo leads from the printed scores. A generic ±0.05 display box cannot guarantee that winner (the lead is only 0.08 points). But if each score is a binary micro-average over the listed number of test questions, the scores lie on an integer count grid. The smallest feasible OpenFlamingo weighted accuracy is approximately **28.4332%**, above the largest feasible MiniGPT4 score **28.3612%** or any other rival's maximum. At **26/24/50**, MiniGPT4 leads, even under the wider display box. The interval witnesses in count-certificate.json allow either nearest-rounding tie convention.
- Thus the identity of the winner is genuinely weight-sensitive **for these historical rows under the stated denominators**, not just an artifact of one-decimal printing. This is not a diagnosis of the full leaderboard or a finding about today's models.

A separate red-team test found a real checker input defect: JSON floating-point radii could change exact tie cases by a tiny amount. The checker now rejects numeric floats and booleans for exact scores, baselines and score radii; supply strings such as `"0.05"`. The regression test includes the exact tie. Nine tests passed in the updated draft. Separately, an independent oracle checked 350 constrained cases, 1,388 weight vectors and 181 tied-winner cases before the input fix. This replay uses published numbers and did not contact any authors.

## Full-discipline follow-up: the winner held, the middle moved

[FULL-MMMU-POLICY.md](FULL-MMMU-POLICY.md) was fixed before computing this pass, with the previous illustrative slice already known. We transcribed all six Test discipline columns and every one of the **11 complete unstarred text+image rows** in [MMMU Table 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Yue_MMMU_A_Massive_Multi-discipline_Multimodal_Understanding_and_Reasoning_Benchmark_for_CVPR_2024_paper.pdf#page=6), covering the printed **10,500 test questions**. We did not add external starred entries, humans or text-only baselines. GPT-4V Playground remains a qualifying row but uses a different interface; the analysis does not standardize the original runs.

Weights start at printed test-question shares, and each may range from half to 1.5 times its baseline share. This scenario is a stress test, not a proposed official ranking. Over the entire continuous policy box:

- **GPT-4V Playground stayed first among these 11 rows.** Its smallest point-score lead was **18.257 percentage points**, and its lead survives the count-based rounding check.
- **Six of ten adjacent pairs in the published ordering can reverse.** For each, a specific policy-valid weighting certifies its reversal for every count vector consistent with the printed cells and overall score. The other four are certified not to flip under this policy and score-count model. Different reversals can need different weights; this is not a claim that all six happen together.
- One easy witness avoids the edge of the policy: move **exactly 3 percentage points of total weight** from Art & Design to Humanities & Social Science, leaving the other four unchanged. Then MiniGPT4-Vicuna-13B scores higher than LLaMA-Adapter2-7B for all compatible count assignments; exact intervals are printed by the test. The rendered-score tie boundary is about **2.276 percentage points of total weight moved**, not itself a strict reversal, and not the exact closest rounding-guaranteed reversal.

The count model requires one binary outcome per listed test item, standard micro-averaging, and nearest rounding to the printed precision; either direction at a half tie is included. Enumerate all count vectors satisfying the six cells **and** the overall row before checking each witness. The certification changes weights, not model predictions, and does not include standard errors or underlying run variation.

### Replay the full-table result

```sh
python3 full_table.py
python3 full_table.py --json
python3 -m unittest discover -v
```

The rational optimizer transfers weight between available highest-margin donors and lowest-margin recipients. Under a fixed half-L1 budget, sorting donors and recipients respectively maximizes removed and minimizes added margin. Positive-gap matched transfers attain those bounds without using one category as both donor and recipient. Interpolate the first zero crossing if a strictly negative margin is reachable, and distinguish that tie boundary from a strict witness. All reported minimum margins were separately verified against all **60 exact box vertices**. The independent mathematical reviewer additionally compared greedy versus brute integer enumeration across **480 generated boxes and 146,064 feasible allocations**, with no disagreement; that is a test of the math, not a claim about benchmark prevalence.

The JSON includes a conservative distance lower bound for any attainable count-consistent reversal, and for some pairs a nearby certified strict witness from a pessimistic per-category envelope. These are not claimed as exact minimum distances under all count uncertainty. The underlying exact methods have prior art as above; the contribution is the bounded, reproducible benchmark application and its explicit uncertainty treatment. No models were run and no maintainers were contacted.
