"""Does the MILP optimiser beat greedy-ROI ranking once contact caps / ROI floors are added?

    python scripts/constraint_study.py   -> prints a table and writes reports/tables/constraint_study.csv
Values: est_* = model beliefs; dr_* = held-out doubly-robust off-policy estimates.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from churnshield import config, optimizer, repository  # noqa: E402

cands, ce = repository.load_candidates("test"), repository.load_causal_eval()
rows = []
for budget, cap, roi in [(10000, None, 0), (10000, 400, 0), (10000, 300, 0), (10000, 200, 0),
                         (10000, None, 3), (10000, 300, 2), (16000, 250, 0), (16000, 350, 1)]:
    for s in ("uplift_greedy", "uplift_optimal"):
        plan = optimizer.select(s, cands, budget, cap, roi)
        rows.append({"budget": budget, "max_customers": cap or 0, "min_roi": roi, "strategy": s,
                     "est_net": round(optimizer.summarize(plan)["est_net"]),
                     "dr_net": round(optimizer.evaluate_plan_dr(plan, ce)["dr_net"])})
df = pd.DataFrame(rows)
key = ["budget", "max_customers", "min_roi"]
g, o = (df[df.strategy == k].drop(columns="strategy").set_index(key) for k in ("uplift_greedy", "uplift_optimal"))
out = g.join(o, lsuffix="_greedy", rsuffix="_optimal")
out["est_gap"] = out["est_net_optimal"] - out["est_net_greedy"]
out["dr_gap"] = out["dr_net_optimal"] - out["dr_net_greedy"]
print(out.to_string())
config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
out.to_csv(config.TABLES_DIR / "constraint_study.csv")
