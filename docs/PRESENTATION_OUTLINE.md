# 10-minute presentation outline

| Min | Slide | Content |
|---|---|---|
| 0-1 | Problem | Discounts go to customers who'd stay anyway or leave regardless; churn models can't tell the difference. |
| 1-2 | Idea | Segments: Persuadable / Sure Thing / Lost Cause / Sleeping Dog. Uplift = P(churn) without offer - with offer. |
| 2-3 | Data and the honest caveat | IBM Telco, 7,043 customers, 26.5% churn. **Only real data**; no offers recorded, so offers = real states (tech support, contract, autopay); effects are observational. |
| 3-4 | Churn model | LightGBM PR-AUC 0.657 vs 0.265 baseline (about logistic regression): value is in the decision layer. |
| 4-5.5 | Do offers work? | Figure `causal_effects.png`: naive vs adjusted. Contract -36 -> -18 pts; support -26 -> -8; **autopay -19 -> -2 (not significant) -> never recommended**. Overlap diagnostics. |
| 5.5-6.5 | Uplift + cross-check | T-/X-Learner on LightGBM, DR-Qini; matches CausalML exactly, EconML closely. Honest: ranking is only modestly better than churn-risk. |
| 6.5-7.5 | Optimiser | MILP: budget, one offer each, contact cap, ROI floor. Budget curve with CI: uplift ~ +19k vs churn-risk -2k at 10k spend. |
| 7.5-8.5 | A/B framework | Real-experiment analysis + digital twin; power, CI, "significant is not profitable". |
| 8.5-9.5 | Live demo | Dashboard: evidence tab -> optimise -> compare -> what-if customer. |
| 9.5-10 | Limits and next steps | Observational estimates, proxy offers, wide CIs -> run a randomised pilot, feed results to `analyze-experiment`. |
