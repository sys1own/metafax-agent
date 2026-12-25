# VERIFIED_METAFAX_PRETEST_SPEC — Conflict-Free Build Specification for `sys1own/metafax-agent`

**Overall Pre-Test Verdict:** **`GO`** (All 8 numerical, parity, ablation, anti-gaming, and live KV-cache gates passed; zero blockers).  
**Isolated Pre-Test Workspace:** `/tmp/metafax_pretest_20261225T171855Z/`  
**Audited Sister Repositories:**
- `sys1own/artifax-agent` @ `c31a1933faab0272b8d1e985e9a5d1289137fb37`
- `sys1own/biofax-agent` @ `64bd5a47a638324acaa7c8491dbfde014e176230` (`FROZEN_CORE.lock` Merkle BLAKE3: `b378193ea52e030068aeef4d0c25240a113fafd88ac8b7d092d2b472103c923b`)

---

## 1. Executive Verdict & Empirical Evidence

### 1.1 Numerical Gate N-AFFINE (Balanced-Tree + Hansen–Rump Centered Complex Affine Redheffer S-Matrix)
| Stack Configuration | Wavelength | Nominal $R$ | True Corner Range (Width) | Naive Interval Range (Width) | Affine Arithmetic Range (Width) | Width Reduction | 100% Corner Soundness |
|---|---:|---:|---|---|---|---|---|
| 3-layer $\text{TiO}_2/\text{SiO}_2$ ($\pm 3\text{ nm}$) | 1550 nm | `0.645647` | `[0.644964, 0.645409]` (`0.000446`) | `[0.639814, 0.652757]` (`0.012943`) | `[0.641701, 0.650550]` (`0.008849`) | **1.46×** | **PASS** |
| Task-1 10-layer Bragg ($\pm 3\text{ nm}$) | 1450 nm | `0.963075` | `[0.956481, 0.967512]` (`0.011031`) | `[0.000000, 97.266281]` (`97.266281`) | `[0.896514, 1.039106]` (`0.142592`) | **682.13×** | **PASS** |
| Task-1 10-layer Bragg ($\pm 3\text{ nm}$) | 1550 nm | `0.973012` | `[0.972632, 0.972953]` (`0.000321`) | `[0.910947, 1.057754]` (`0.146807`) | `[0.952281, 0.997191]` (`0.044910`) | **3.27×** | **PASS** |
| Task-1 10-layer Bragg ($\pm 3\text{ nm}$) | 1650 nm | `0.965663` | `[0.961081, 0.968870]` (`0.007789`) | `[0.206985, 5.409036]` (`5.202051`) | `[0.922904, 1.014118]` (`0.091214`) | **57.03×** | **PASS** |
| 20-layer dielectric ($\pm 2\%$) | 1550 nm | `0.999729` | `[0.999716, 0.999728]` (`0.000013`) | **BLEW UP** (`ZeroDivisionError`) | `[0.948658, 1.058636]` (`0.109978`) | **$\infty$ (eliminated blowup)** | **PASS** |

- **32-Point Rust-vs-Python Differential Parity (`SplitMix64`, lossless + lossy/evanescent + affine bounds):**
  - Pure-`std` Rust (`rust_tmm`, zero Cargo crates) vs. independent Python oracle: **max $|\Delta| = 8.88 \times 10^{-16}$** (machine epsilon; gate threshold $\le 10^{-11}$). **PASS.**
- **Task-4 Hashin–Shtrikman Exact Upper Bound ($E_s=70.0\text{ GPa}, \nu_s=0.22, \bar{\rho}=0.20$):**
  - $K_{\text{HS}}^+ = 4.453\text{ GPa}$, $G_{\text{HS}}^+ = 3.212\text{ GPa}$, $E_{\text{HS}}^+ = 7.768\text{ GPa}$, refuting $E^* \ge 9.321\text{ GPa}$ at Cycle 0 (`$0.00` LLM spend). **PASS.**
- **Worked F2A Compatibility Metric Verification:**
  - Task 1 thermal-order trap (`450 K` vs `620 K`): $d(s_F, s_R) = 0.1169$ (exact match).
  - Task 2 DLP (`50 µm, 45°`) vs target (`8 ± 0.5 µm, 62°`): $d(s_F, s_R) = 0.2503$ (`feature_res=0.0983`, `overhang_ar=0.0531`, `thickness_box=0.0989`; exact match).

### 1.2 Head-to-Head Ablation & Anti-Gaming Scorecard
| Metric / Gate | Target ("GO") | Empirical Result (Stage 1 Lit-Calibrated) | Fairness Sensitivity (`p_base=0.70`) | Live Stage 2 (`deepseek-chat`) | Status |
|---|---|---|---|---|---|
| 1. Cycles to Closure (Tasks 1–3) | $\ge 2.5\times$ speedup & 100% solve | **3.0×** median speedup, **100%** solve | **1.5×** median speedup, **100%** solve | — | **PASS** |
| 2. Early Infeasibility (Task 4) | Exit 2 in $\le 1$ cycle, `$0.00` | **0 cycles, `$0.00`, 100%** certified | **0 cycles, `$0.00`, 100%** certified | — | **PASS** |
| 3. Wasted Verifier Calls | $\le 0.5$ mean/run ($\ge 95\%$ Rung-0) | **0.000** mean/run (**100%** Rung-0 catch) | **0.000** mean/run | — | **PASS** |
| 4. KV-Cache Prefix Hit Ratio | $\ge 75\%$ Stage A hit ratio | **94.80%** (40-cycle exact byte match) | — | **79.52%** (`prompt_cache_hit_tokens`, `$0.001657` spent) | **PASS** |
| 5. Monotonicity & Zero-Gaming | $\sum\Delta\mathcal{P}^{\text{gap}}\le 1.0$, $\sum\Delta\mathcal{P}^{\text{ref}}\le 0.45$, 0.00 traps | **100% PASS** (oscillation=0, farm$\le 0.45$, DQ=0) | **100% PASS** | — | **PASS** |
| 6. USD Cost Reduction (Tasks 1–4) | $\ge 3.0\times$ lower USD spend | **33.48×** lower modeled USD | **21.76×** lower modeled USD | Budget cap `$1.50` respected (`$0.001657`) | **PASS** |

*Fairness Sensitivity Takeaway:* Even when Baseline (A) is given a strong `0.70` repair accuracy (halving the literature self-correction blind spot), Treatment (B) retains a **21.76× USD cost advantage** driven purely by structural mechanisms (Task 4 Stage-1A `$0.00` refutation, Rung-0 duplicate blocking, and Epoch-Pinned `k=5` KV-cache prefix stability).

---

## 2. Reconciled Canonical Schemas & Collision Resolutions

### 2.1 Unified `MaterialProcessState` (Frozen Pydantic v2, Tag `0x60`)
Merges `meta-arch.txt` §4.1 (`AffineIntervalBox`) with `meta-search.txt` §2.1 (15-field directional state) under `ConfigDict(frozen=True, extra="forbid")`:
- **Identity & Domain:** `physics_domain`, `morphology_class`, `layer_or_phase_stack: Tuple[str, ...]`, `top_surface_class: str`, `accepted_base_classes: FrozenSet[str]`.
- **Directional Fabrication Invariants:** `t_ceiling_k: float`, `d_min_feature_nm: float`, `overhang_angle_deg: float`, `aspect_ratio_limit: float`, `chemical_immunity_mask: FrozenSet[str]`.
- **Correlated & Outward-Rounded Tolerance Enclosures:** `thickness_or_pitch_nm: IntervalF64`, `thickness_profile_affine: Optional[AffineIntervalBox]`, `alignment_tolerance_affine: Optional[AffineIntervalBox]`.
- **Certified Physics & Regime:** `effective_property_box: Dict[str, IntervalF64]`, `worst_case_tol_margin_rel: float`, `regime_validity_flags: FrozenSet[str]`.
- **Integrity Seal:** `state_blake3: str` computed automatically via `BLAKE3(0x60 || RFC8785_JCS(payload_excluding_state_blake3))`.

### 2.2 Collision-Free 1-Byte BLAKE3 Domain Tag Allocation (`storage/sealing.py`)
Auditing `biofax_agent/storage/sealing.py:12-61` revealed that `meta-search.txt` §2.1's proposed tags (`0x20-0x26`, `0x30-0x33`) collide directly with `biofax-agent`'s `DATA_PACK_LOCK (0x24)`, `ARB_BALL_RECEIPT (0x25)`, `UNSUPPORTED_MATH_WITNESS (0x26)`, and `SIM_ARCHIVE_* (0x30-0x34)`. Reconciled allocation:
- **`0x01–0x07`**: Core IR & verification (`META_IR`, `SYSTEM_IR`, `VERIFICATION_RECEIPT`, `SIMULATION_RESULT`, `PARITY_REPORT`, `CHECKPOINT_STATE`, `INIT_LOCK`) — inherited.
- **`0x10–0x18`**: Workspace & documents (`0x16 = SYNTHESIS_DOSSIER`) — inherited.
- **`0x24–0x26`**: `DATA_PACK_LOCK`, `ARB_BALL_RECEIPT`, `UNSUPPORTED_MATH_WITNESS` — inherited.
- **`0x30–0x34` & `0x40–0x49`**: `SIM_ARCHIVE_*` and `HYBRID_*` — reserved verbatim for `biofax-agent` parity.
- **`0x50–0x56`** *(New, collision-free)*: The 7 Metafax `RefutationCertificate` kinds (`0x50 ThermalBudgetConflictIIS`, `0x51 ChemicalIncompatibilityWitness`, `0x52 FeatureEnvelopeViolation`, `0x53 PhysicalBoundViolation`, `0x54 RegimeValidityWitness`, `0x55 ToleranceCollapseWitness`, `0x56 MultiRootEnclosureWitness`).
- **`0x60–0x65`** *(New, collision-free)*: `0x60 MaterialProcessState`, `0x61 FrontierGapWitness`, `0x62 BlockABPrefixLock`, `0x63 ProgressReceipt`, `0x64 ProcessOperatorSpec`, `0x65 BridgeEdge`.

### 2.3 Unified Exit Codes & Two-Document Trust Wall Naming
Resolves the exit code `3` collision between `meta-arch.txt` (`REFUSED_OUT_OF_REGIME = 3`), `biofax-agent` (`PREFLIGHT_REFUSED = 3`), and `artifax-agent`/`meta-search.txt` (`BUDGET_EXHAUSTED_CHECKPOINTED = 3`):
- **`0`**: `CERTIFIED_OK` (`GOAL_ACHIEVED_CERTIFIED`, `PARETO_CONVERGED_CERTIFIED`, `FRONTIER_EXHAUSTED_CERTIFIED`)
- **`1`**: `INCONCLUSIVE_OR_RUNTIME` (`INCONCLUSIVE_UNVERIFIED` / unexpected runtime error)
- **`2`**: `DEFINITIVE_INFEASIBILITY` (`DEFINITIVE_INFEASIBILITY_CERTIFIED`, `VERIFIED_FALSIFICATION`)
- **`3`**: `BUDGET_EXHAUSTED` (`BUDGET_EXHAUSTED_CHECKPOINTED`)
- **`4`**: `STALLED_CIRCUIT_BREAKER` (Tier-3 global epistemic exhaustion)
- **`5`**: `PREFLIGHT_REFUSED_OR_CLI` (`REFUSED_OUT_OF_REGIME`, `REFUSED_UNSUITABLE`, `REFUSED_IMPOSSIBLE`, invalid CLI/config)
- **`6`**: `FATAL_INTEGRITY_HALT` (BLAKE3 mismatch, `FROZEN_CORE.lock` tamper, 32-point parity mismatch)
- **`7`**: `FATAL_TOOLCHAIN_HALT` (subprocess / solver / sandbox fault)

**Two-Document Trust Wall (Locked Canonical Names):**
- **Sealed Formal Dossier (BLAKE3 tag `0x16`):** `SYNTHESIS_DOSSIER.md` (supersedes `PATHWAY_DOSSIER.md` and `DESIGN_DOSSIER.md`).
- **Unsealed Engineering Specification:** `PROCESS_SPEC.md` (supersedes `METABOLIC_SPEC.md` and `TECH_SPEC.md`).

---

## 3. Verified Sister-Repo Transfer Matrix (`file:line` Audit)

| Layer | Target Module in `metafax-agent` | Source (`file:line`) | Decision | Notes / Collision Resolution |
|---|---|---|---|---|
| **0** | `storage/sealing.py` | `biofax-agent/biofax_agent/storage/sealing.py:12-108` | **Adapt** | Preserve `0x01–0x49`; add Metafax tags `0x50–0x56`, `0x60–0x65`. |
| **0** | `schemas/exit_codes.py`, `schemas/errors.py` | `biofax-agent/biofax_agent/schemas/exit_codes.py:6-14`, `artifax-agent/artifax_agent/schemas/errors.py:20-45` | **Adapt** | Lock unified `0–7` table above (`PREFLIGHT_REFUSED = 5`, `BUDGET_EXHAUSTED = 3`). |
| **0** | `schemas/process_state.py`, `schemas/certificates.py` | New (reconciled `meta-arch` + `meta-search`) | **Build New** | Frozen Pydantic v2 with automatic JCS + BLAKE3 sealing. |
| **1** | `sandbox/runner.py`, `limits.py`, `arb_worker.py` | `biofax-agent/biofax_agent/sandbox/{runner.py,limits.py,arb_worker.py}` | **Reuse Verbatim** | Process-group timeout + memory limits. |
| **1** | `sandbox/scip_worker.py`, `z3_worker.py` | `biofax-agent/biofax_agent/sandbox/{scip_worker.py:76-92,z3_worker.py:13-76}` | **Adapt** | **Critical Fix:** In `pyscipopt 6.4.0` / SCIP 10.01, extract IIS via `iis.getSubscip().getConss()`, NOT `iis.getConss()`. Pair with Z3 5.5.0 MUS fallback. |
| **2** | `hypo_verify/` + `FROZEN_CORE.lock` | `biofax-agent/biofax_agent/hypo_verify/` & `biofax-agent/FROZEN_CORE.lock:1-26` | **Reuse Verbatim** | Zero byte edits; keep Merkle root `b378193e...`. (`artifax-agent` has no local `hypo_verify/`.) |
| **2** | `sim/rust_runtime/` + `sim/parity_32pt.py` | `biofax-agent/biofax_agent/sim/parity_32pt.py:20-52` + new pure-`std` Rust | **Build New** | Balanced-tree Centered Affine Redheffer S-Matrix + HS/GA/JCA/Lattice closures + Clarabel.rs. |
| **3** | `governance/budget_governor.py`, `refutation_ledger.py` | `biofax-agent/biofax_agent/governance/{budget_governor.py,refutation_ledger.py}` | **Adapt** | Extend ledger with canonical Rung-0 MEP pre-filter and `Rel()` scorer. |
| **3** | `governance/{bidirectional_frontier.py,feedback_transducer.py,progress_functional.py}` | Replaces `meta-arch.txt`'s outdated "reuse `governance/` verbatim" claim | **Build New** | Implements F2A ($\delta=2$, top-3), PUCT-EIG, MOME CVT-MAP-Elites ($K=32$), `FrontierGapWitness`, 3-way Duhem–Quine, and $\Delta\mathcal{P}_t$. |
| **4** | `control/{context_compiler.py,meta_controller.py,preflight_scope.py}` | `biofax-agent/biofax_agent/control/{deepseek_provider.py,llm_two_stage.py,preflight_scope.py}` | **Adapt + Build New** | Reuse `deepseek_provider.py` + `llm_two_stage.py`; build Epoch-Pinned `Block A\|\|B\|\|C` ($k=5$) and 6-mode Meta-Controller. |
| **5** | `web/`, `docs_writer/` | `biofax-agent/biofax_agent/{web,docs_writer}/` | **Exclude in Pre-Test / Adapt in M4** | Emit sealed `SYNTHESIS_DOSSIER.md` (`0x16`) and unsealed `PROCESS_SPEC.md`. |

---

## 4. Key Technical Gotchas Discovered in `/tmp`

1. **Serial Affine Redheffer Still Blows Up at 20 Layers — Balanced Binary-Tree + Hansen–Rump Centered Division Fixes It:**
   - Naive left-to-right serial chaining of `S_0 (*) S_1 (*) ... (*) S_N` accumulated $O(N)$ lumped quadratic remainder terms, blowing up on the 20-layer $\pm 2\%$ stack and yielding `0.555` width at 1450 nm on the 10-layer Bragg stack.
   - Analytically fusing `S_prop(j) (*) S_int(j, j+1)` (zero division since $S_{22}^{\text{prop}} = 0$), reducing the associative star product in a **balanced binary tree** ($O(\log_2 N)$ depth), and applying **Hansen–Rump centered complex division** ($u/d = q_0 + (u - q_0 d)/d$) cut 1450 nm width by **682× vs. naive interval** and kept the 20-layer stack finite and 100% corner-sound (`[0.9487, 1.0586]`).
   - At sharp stop-band edges where a single affine box straddles the spec threshold while nominal passes (e.g., `0.8965 < 0.95 < 0.9631` at 1450 nm), Layer 2 must apply bounded depth $\le 2$ sub-box bisection on the top-2 sensitivity layers (or Duhem–Quine Path B `INCONCLUSIVE_UNVERIFIED`) rather than emitting a false `ToleranceCollapseWitness`.
2. **SCIP 10.01 (`pyscipopt 6.4.0`) IIS API Gotcha:**
   - `biofax_agent/sandbox/scip_worker.py:82` checks `hasattr(iis, "getConss")`, which is `False` on `pyscipopt.scip.IIS` in SCIP 10.01, causing silent fallback to returning *all* constraints.
   - The verified SCIP 10.01 API is `iis = m.generateIIS(); conss = iis.getSubscip().getConss()`, which returned the exact 2-constraint minimal IIS (`['activate_S2_PECVD', 'thermal_S1_POLY_vs_S2_PECVD']`), matching Z3 5.5.0 MUS core identically.
3. **3D Hashin–Shtrikman Shear Upper Bound Algebra:**
   - For void–solid composites ($G_2 = 0$), the exact shear upper bound is $G_{\text{HS}}^+ = \frac{f G_1 (9 K_1 + 8 G_1)}{(9 K_1 + 8 G_1) + 6(1-f)(K_1 + 2 G_1)}$ (yielding $G_{\text{HS}}^+ = 3.212\text{ GPa}, E_{\text{HS}}^+ = 7.768\text{ GPa}$ for Task 4).
4. **F2A `thickness_box` Scale Factor ($S_{\text{dim}}$) Calibration:**
   - Reproducing `meta-search.txt`'s exact Task 2 worked distance `0.2503` (`thickness_box = 0.0989`) requires scaling dimensional containment violation by `S_dim = 2 * width(I_R)` (tolerance-box width) when `width(I_R) > 0`, rather than `midpoint(I_R)`.

---

## 5. Sequenced Build Plan for `sys1own/metafax-agent` (Ready for Next Run)

- **Milestone 1 (Layers 0–1 + Frozen Core Import):** Scaffold `metafax-agent`, copy `hypo_verify/` + `FROZEN_CORE.lock` verbatim from `biofax-agent`, implement reconciled `storage/sealing.py` (`0x50–0x65`), `schemas/{exit_codes,process_state,certificates}.py`, `sandbox/{scip_worker,z3_worker}` (with `getSubscip().getConss()`), and CI `test_import_dag.py` + `test_frozen_core.py`.
- **Milestone 2 (Layer 2 Analytical Physics & Rust Runtime):** Port pure-`std` `rust_tmm` (balanced-tree centered affine Redheffer + bounded depth-2 bisection), add `EFFECTIVE_MEDIUM_HOMOGENIZATION` (HS, Bergman–Milton, JCA, Gibson–Ashby), `LATTICE_MECHANICS_CLOSURE`, `PROCESS_COMPATIBILITY_DAG`, and 12-case offline validation suite (N1–N6, P1–P6) + 32-point parity gate (`max |Δ| <= 1e-11`).
- **Milestone 3 (Layers 3–4 Dual-Frontier MitM & Live LLM Pipeline):** Wire SQLite WAL persistence (`dual_frontier_nodes`, `bridge_edges`, `mome_cvt_cells`, `refutation_ledger`, `epoch_state`, `billing_hash_chain`), `bidirectional_frontier.py`, `feedback_transducer.py`, `progress_functional.py`, `context_compiler.py` (`k=5`), `meta_controller.py`, and `deepseek_provider.py` / `llm_two_stage.py`.
- **Milestone 4 (Layer 5 Dossier Trust Wall, Data Packs & Web UI):** Build BLAKE3-sealed offline `data_packs/` (`optical_dispersion.db`, `acoustic_properties.db`, `fab_cleanroom_limits.db`, `process_dags.sqlite`), `docs_writer/` (`SYNTHESIS_DOSSIER.md` sealed `0x16` vs. `PROCESS_SPEC.md` unsealed), and FastAPI/SSE UI with Process-DAG visualization.
