# Confirmation of candidate changes

Generated 2026-11-28 06:19 · k = 8 · tuning set 36 questions · hold-out set 17 questions · baseline = current defaults.

Baseline hold-out: recall@8 0.91, MRR 0.80, composite 0.849. Cells are the paired composite difference vs the baseline with a 95% bootstrap interval; ★ = interval excludes 0.

| Candidate change | Tuning set Δ | Hold-out recall / MRR | Hold-out Δ | Verdict |
|---|---|---|---|---|
| {"hyde_num_docs": 3} | +0.042 [+0.011, +0.079] ★ | 0.97 / 0.77 | +0.012 [-0.062, +0.098] | plausible (significant on tuning set, non-negative on hold-out, not significant there) |
| {"hyde_num_docs": 2} | +0.017 [-0.013, +0.050] | 0.91 / 0.73 | -0.037 [-0.092, +0.000] | not confirmed (no reliable difference) |
| {"graph_reserved_slots": 0} | +0.007 [+0.000, +0.022] | 0.97 / 0.80 | +0.032 [+0.000, +0.096] | not confirmed (no reliable difference) |
| {"graph_reserved_slots": 1} | +0.000 [+0.000, +0.000] | 0.97 / 0.80 | +0.032 [+0.000, +0.096] | not confirmed (no reliable difference) |
| {"graph_boost": 0.0} | +0.027 [-0.012, +0.070] | 0.91 / 0.84 | +0.025 [+0.000, +0.075] | not confirmed (no reliable difference) |
| {"graph_boost": 0.15} | +0.012 [+0.000, +0.029] | 0.91 / 0.80 | +0.002 [+0.000, +0.005] | not confirmed (no reliable difference) |
| {"graph_boost": 0.6} | -0.012 [-0.029, +0.000] | 0.91 / 0.76 | -0.016 [-0.048, +0.000] | not confirmed (no reliable difference) |
| {"image_weight": 0.0} | +0.032 [+0.008, +0.061] ★ | 0.91 / 0.78 | -0.009 [-0.068, +0.038] | not confirmed (no reliable difference) |
| {"image_weight": 0.5} | +0.000 [+0.000, +0.000] | 0.91 / 0.77 | -0.015 [-0.046, +0.000] | not confirmed (no reliable difference) |
| {"hyde_blend_alpha": 0.5} | +0.010 [-0.015, +0.035] | 0.97 / 0.81 | +0.033 [+0.000, +0.098] | not confirmed (no reliable difference) |
| {"hyde_blend_alpha": 0.85} | -0.006 [-0.035, +0.017] | 0.97 / 0.81 | +0.033 [+0.000, +0.098] | not confirmed (no reliable difference) |
| {"use_hyde": false} | +0.014 [-0.022, +0.053] | 0.97 / 0.77 | +0.012 [-0.062, +0.098] | not confirmed (no reliable difference) |
| {"dense_weight": 1.5} | +0.007 [-0.016, +0.033] | 0.91 / 0.80 | +0.000 [+0.000, +0.000] | not confirmed (no reliable difference) |
| {"sparse_weight": 1.5} | +0.011 [-0.017, +0.041] | 0.91 / 0.83 | +0.014 [+0.000, +0.042] | not confirmed (no reliable difference) |

The hold-out set is small (17 questions), so only large effects can clear the bar; 'not confirmed' means unproven, not harmless.
