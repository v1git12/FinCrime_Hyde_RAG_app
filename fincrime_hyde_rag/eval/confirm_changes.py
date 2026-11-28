"""Confirm (or refute) candidate hyperparameter changes on questions they were NOT found on.

    python eval/confirm_changes.py                                   # built-in candidate list
    python eval/confirm_changes.py --candidate '{"hyde_num_docs": 3}' --candidate '{"graph_reserved_slots": 0}'
    python eval/confirm_changes.py --out eval/reports/confirmation.md

Each candidate is compared with the default configuration, paired per question, on (a) the tuning set (data/gold.json,
where the triage agent found it) and (b) the hold-out set (data/gold_holdout.json, never used for tuning). A change is
"confirmed" only if the hold-out gain is positive with a 95% interval above zero, or - for cost-free switches - if the
hold-out is non-negative and the tuning-set gain was already significant. Anything else is reported as not confirmed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as cfg  # noqa: E402
from retrieval_triage import Harness, HydeCache, agg, comps, md_table, snapshot_store  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.retrieval_eval import audit_gold, load_gold, paired_bootstrap  # noqa: E402

DEFAULT_CANDIDATES = [
    {"hyde_num_docs": 3}, {"hyde_num_docs": 2}, {"graph_reserved_slots": 0}, {"graph_reserved_slots": 1},
    {"graph_boost": 0.0}, {"graph_boost": 0.15}, {"graph_boost": 0.6}, {"image_weight": 0.0}, {"image_weight": 0.5},
    {"hyde_blend_alpha": 0.5}, {"hyde_blend_alpha": 0.85}, {"use_hyde": False}, {"dense_weight": 1.5}, {"sparse_weight": 1.5},
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=cfg.defaults()["final_top_k"])
    ap.add_argument("--tune", default=str(ROOT / "data" / "gold.json"))
    ap.add_argument("--holdout", default=str(ROOT / "data" / "gold_holdout.json"))
    ap.add_argument("--candidate", action="append", default=[], help="JSON dict of parameter overrides (repeatable)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "reports" / "confirmation.md"))
    args = ap.parse_args()
    candidates = [json.loads(c) for c in args.candidate] or DEFAULT_CANDIDATES

    tmp = Path(tempfile.mkdtemp(prefix="confirm-"))
    snapshot_store(cfg.STORE_DIR, tmp)
    pipe = Pipeline(store_dir=tmp)
    if not pipe.load():
        sys.exit("no usable index in storage/ - ingest first")
    hyde = HydeCache()
    sets = {"tuning": load_gold(Path(args.tune)), "hold-out": load_gold(Path(args.holdout))}
    model = cfg.defaults()["hyde_model"]
    harness = {}
    for name, gold in sets.items():
        stats = hyde.ensure(pipe, [g["question"] for g in gold], model)
        h = Harness(pipe, gold, hyde, args.k)
        problems = [f for f in audit_gold(gold, dict(h.corpus)) if f["code"] in ("stale_evidence", "missing_source", "phrase_split_by_chunking")]
        print(f"{name}: {len(gold)} questions, hypothetical docs {stats}, gold defects: {[f['code'] for f in problems] or 'none'}")
        if problems:
            sys.exit("golden-set defects found; fix the evidence before confirming anything: " + json.dumps(problems)[:400])
        harness[name] = (h, [g["id"] for g in gold])

    base = {n: h.run({}) for n, (h, _) in harness.items()}
    rows, verdicts = [], []
    for cand in candidates:
        cells, pbs = [], {}
        for n, (h, ids) in harness.items():
            res = h.run(cand)
            pb = paired_bootstrap(comps(base[n], ids), comps(res, ids))
            pbs[n] = pb
            cells.append(f"{pb['diff']:+.3f} [{pb['lo']:+.3f}, {pb['hi']:+.3f}]" + (" ★" if pb["lo"] > 0 or pb["hi"] < 0 else ""))
            if n == "hold-out":
                a = agg(res, ids)
                cells.insert(0, f"{a['recall']:.2f} / {a['mrr']:.2f}")
        t, hd = pbs["tuning"], pbs["hold-out"]
        if hd["lo"] > 0:
            verdict = "CONFIRMED (hold-out gain, CI above 0)"
        elif t["lo"] > 0 and hd["diff"] >= 0:
            verdict = "plausible (significant on tuning set, non-negative on hold-out, not significant there)"
        elif hd["hi"] < 0 or (t["hi"] < 0):
            verdict = "WORSE - do not apply"
        else:
            verdict = "not confirmed (no reliable difference)"
        verdicts.append({"candidate": cand, "tuning": t, "holdout": hd, "verdict": verdict})
        rows.append([json.dumps(cand), cells[1], cells[0], cells[2], verdict])

    b_h, ids_h = harness["hold-out"]
    L = [f"# Confirmation of candidate changes\n", f"Generated {datetime.now():%Y-%m-%d %H:%M} · k = {args.k} · tuning set {len(sets['tuning'])} questions · "
         f"hold-out set {len(sets['hold-out'])} questions · baseline = current defaults.\n",
         f"Baseline hold-out: recall@{args.k} {agg(base['hold-out'], ids_h)['recall']:.2f}, MRR {agg(base['hold-out'], ids_h)['mrr']:.2f}, "
         f"composite {agg(base['hold-out'], ids_h)['comp']:.3f}. Cells are the paired composite difference vs the baseline with a 95% bootstrap interval; ★ = interval excludes 0.\n",
         md_table(["Candidate change", "Tuning set Δ", "Hold-out recall / MRR", "Hold-out Δ", "Verdict"], rows),
         "\nThe hold-out set is small (17 questions), so only large effects can clear the bar; 'not confirmed' means unproven, not harmless.\n"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps(verdicts, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {out}")
    for v in verdicts:
        print(f"  {json.dumps(v['candidate']):<34} tuning {v['tuning']['diff']:+.3f}  hold-out {v['holdout']['diff']:+.3f}  -> {v['verdict']}")


if __name__ == "__main__":
    main()
