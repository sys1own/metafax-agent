# Live base verification report

Date: 2026-12-25 (UTC). Suite: `tests/test_live_metafax_deepseek.py -m live`, real DeepSeek responses, no mocks, no
task-specific prompt text. Models as configured in `metafax_agent/pricing.json`. Costs are provider-reported tokens
priced from that file; they are not an invoice.

## Final matrix (one run of the committed suite, 8 tests passed)

| Case | Verdict | Exit | Cycles | Calls | Cache hit ratio | Settled USD |
|---|---|---|---|---|---|---|
| L0a out of regime | REFUSED_OUT_OF_REGIME, no workspace | 5 | 0 | 0 | - | 0 |
| L0b off domain | REFUSED_UNSUITABLE, no workspace | 5 | 0 | 0 | - | 0 |
| L1 Bragg stack over polymer | GOAL_ACHIEVED_CERTIFIED | 0 | 1 | 2 | 0.850 | 0.004495 |
| L2 lattice resolution gap | GOAL_ACHIEVED_CERTIFIED | 0 | 1 | 2 | 0.882 | 0.012031 |
| L3 target property box | GOAL_ACHIEVED_CERTIFIED | 0 | 1 | 2 | 0.890 | 0.006299 |
| L4 Hashin-Shtrikman bound | DEFINITIVE_INFEASIBILITY_CERTIFIED | 2 | 0 | 0 | - | 0 |
| L5 checkpoint and resume | BUDGET_EXHAUSTED_CHECKPOINTED (3), then GOAL_ACHIEVED_CERTIFIED | 0 | 2 | 4 | 0.869 | 0.006226 |
| L5 probe and tamper | probe 0; tampered audit and probe | 6 | - | 0 | - | 0 |

Total for this run: 0.029050 USD against a ceiling of 2.50. Every live call made while building this release,
including earlier exploratory runs, totals about 0.17 USD. No call ended with `finish_reason=length`.

## Per-case notes

- **L1.** PECVD (620 K) replaced by PEALD (343 K). Worst sampled reflectance 0.963247 at 1450 nm, certified lower
  bound 0.951465 (threshold 0.95). Audit clean before and after `metafax spec`.
- **L2.** Witness `FEATURE_RESOLUTION_GAP`; DLP replaced by a two-photon process. Effective modulus 0.08509 E_s
  (threshold 0.080). Across five live runs of this task the model chose `2GL_POSS` three times and `2PP_IPDIP`
  twice. No run added a conformal coating or pivoted to TPMS.
- **L3.** Two families were refuted at cycle 0 for zero tokens (tolerance collapse, chemical incompatibility) and
  the third was certified in one probe. All ledger entries are `NEGATIVE_CONSTRAINT_ONLY`. The diversity-pivot
  mode was therefore never entered in this live run.
- **L4.** Upper bound E = 7.768 GPa against a request of 9.321 GPa. No model call.
- **L5.** The test tightens the real `BudgetGovernor` cap to the amount already spent after the first live cycle,
  so the second reservation is refused and the run checkpoints. `metafax resume --budget-usd` completes it.
  Cycle 1 stayed at 0.003552 USD (not bought again); cycle 2 cost 0.002673 USD.

## Cache telemetry, with its limits

`prompt_cache_hit_tokens` is stored per call in the ledger. The high ratios above reflect a provider cache already
warmed by earlier identical runs. In the first cold two-cycle run, the reasoning stage had no cache hit in either
cycle (the new operator priors forced an epoch rollover between them), while the JSON stage hit 512 tokens.
Cold single runs will therefore show much lower ratios than this table.

## Tight budgets

Worst-case holds are several times larger than typical spend. A run with a 0.016 USD cap still completed two
cycles (actual spend 0.0074 USD), using the Protected Closing Reserve for the second.

## Differences from the build request

- L2 accepts either two-photon operator or a TPMS pivot; the request named `2GL_POSS` with a conformal coating, or
  TPMS. The bundled data give no physical reason to reject `2PP_IPDIP`.
- At 1450 nm the second-order centered form certifies Task 1 without subdivision (first-order lower bound 0.9246
  straddles 0.95). Bounded bisection is exercised by the 0.975 variant (L5, depth 1).
