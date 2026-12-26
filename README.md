<h2 align="left">
  <img src="metafax_agent/static/metafax-emblem.svg" width="72" valign="middle" alt="Metafax-Agent Emblem">&nbsp;&nbsp;Metafax-Agent
</h2>

Metafax-Agent is a local, offline-first workspace, on the command line and in the browser, for designing and checking architected metamaterials and the fabrication process sequences that would build them. A language model may propose edits to a design. It never decides whether a design passes: that is done by deterministic physics closures, interval arithmetic and constraint solvers in this repository.

---

## 1. What it is, in plain English

A design request such as "a five-pair TiO<sub>2</sub>/SiO<sub>2</sub> Bragg mirror with reflectance of at least 0.95 from 1450 to 1650 nm, on top of a polymer layer that must not exceed 450 K" hides two separate questions:

1. Does the structure have the property, including when every layer is a few nanometres off?
2. Can it actually be built, in that order, with tools that do not destroy what is already there?

Metafax-Agent answers both, and keeps them separate from the thing that proposes ideas.

- **Falsification first.** Known designs are tested against the request before any model call. A failure produces a certificate naming the exact cause, and that cause is remembered so it is not tried again.
- **Two search directions that meet.** A forward set of concrete designs and a reverse set of target-satisfying architectures are compared by a numeric gap. The model is asked only to close a named gap (for example "this step runs at 620 K, the layer beneath tolerates 450 K").
- **Hard spending limit.** Every model call reserves its worst-case cost in advance against the cap you set.
- **Crash-resumable.** Progress is checkpointed to a local SQLite database. Completed calls are not bought again.
- **Tamper-evident result.** The dossier is sealed with BLAKE3, and `metafax audit` re-verifies the whole workspace offline.

---

## 2. Scope and what a certificate means

| In scope | Out of scope |
|---|---|
| Optical and photonic multilayers | Full-wave FDTD or FEM problems, freeform or non-periodic 3D geometry |
| Acoustic absorbers (equivalent-fluid transfer matrix) | Weapons, military, stealth or hypersonic applications |
| Mechanical architected lattices | Anything that is not a metamaterial design or verification task |
| Layered thermal laminates and homogenized composites | Laboratory or machine control, recipes for chemical synthesis |
| Ordering of standard cleanroom and additive process steps | Replacing experiments |

Out-of-scope requests are refused by a deterministic preflight before any workspace is created or any money is spent (exit code 5).

**Stated limits are enforced or refused.** A total thickness cap (optical and acoustic stacks) and thickness tolerances in percent, nm, um or mm become part of the locked task and are checked on every design. Only normal incidence is certified, so an oblique angle is refused. A quantitative limit that cannot be bound to the locked task, such as a thickness cap on a homogenized thermal laminate, is refused by name (exit code 5) rather than ignored. When isotropic stiffness is required, directional lattices are excluded.

**Sealed data-pack coverage.** The bundled data packs currently seal reference families for four domains: Optical / Photonic (4 families: 1st- and 3rd-order Bragg, air-gap Al mirror, antireflection), Mechanical Lattice (3 families: pyramidal, gyroid TPMS, octet truss), Acoustic / Phononic (2 families: labyrinthine channel and gyroid porous absorbers), and Thermal (1 family: Copper/PDMS laminate). Passive RF / THz has no sealed reference data pack yet and is shown as disabled in the workspace until sealed RF/THz dispersion and process packs are added.

**Conditional feasibility.** A certified verdict means that the design satisfies the stated targets under the analytical closures named in its dossier, the stated tolerance box, and a list of empirical priors (material constants, process temperatures, minimum feature sizes, etch selectivity) that you approved. It does not cover adhesion, deposition kinetics, residual stress, roughness or any full-wave effect. The bundled data packs are curated prototype values, not measurements of your tools.

---

## 3. How it works

### Verification

- **Layered optics and acoustics.** A Redheffer star-product scattering matrix is reduced as a balanced binary tree. Thickness tolerances are carried as affine interval boxes with centered complex division, in Python and again in a dependency-free Rust kernel. When one box straddles a threshold that the nominal design passes, the most sensitive layers are subdivided before any conclusion. Deep lossless stacks are also bounded layer by layer in polar form, which stays tight at dozens of layers. An enclosure that still cannot decide is reported as inconclusive, never as a failure.
- **Lattices and composites.** Gibson-Ashby and Euler buckling closures, Hashin-Shtrikman, Wiener and Maxwell-Garnett bounds. A target above a universal upper bound is refuted immediately with a proof of infeasibility.
- **Process sequence.** Each step is an operator with a temperature, a smallest feature, a tolerance and etch chemistry. The sequence is solved as a 0/1 system; SCIP extracts a minimal conflicting set and Z3 an independent unsat core, and the two must agree.
- **Parity.** 32 fixed design points are evaluated by both the Python and the Rust implementations and must agree to 1e-11.
- **Gates.** Eight epistemic gates (locked inputs, certificate, no inactive layers, consistency, parity, approved assumptions, non-duplicate, non-trivial) must all pass before a design is certified.

### Search

Cycle 0 costs nothing: reference architectures are instantiated, evaluated, and either certified, kept as a bridge candidate, or pruned. A family is pruned only on a proof (an analytical bound or a complete search of its finite choices); failing to find a repair leaves it open, and an exhausted-frontier verdict requires every family to be excluded this way. Each later cycle picks one candidate, sends the model a compact description of its gap, receives a constrained JSON edit, rejects edits that are already refuted without running any solver, and verifies the rest. The prompt is built from three blocks whose prefix stays byte-identical for up to five cycles, or until the search changes direction, so provider prompt caching applies.

A directive that asks for a Pareto trade-off keeps refining after the first certified design, at no model cost. Every member of the frontier passes the full certificate. The run is called converged only with at least three non-dominated designs whose dominated volume gained under 0.5 percent in each of the last four rounds.

### Documents in a workspace

| File | Sealed | Purpose |
|---|---|---|
| `SYNTHESIS_DOSSIER.md` | yes | Inputs, assumptions, certified design and margins, refutations, parity receipt, cost ledger |
| `run_manifest.json` | yes | Binds the dossier, directive, ledger head, data packs and frozen core |
| `PROCESS_SPEC.md` | no | Human-readable build notes, safe to edit, created by `metafax spec` |
| `PROGRESS_LOG.md` | no | Append-only history of runs and resumes |
| `state.db` | chained | Search state, hash-chained billing ledger, checkpoints |

---

## 4. Install

Requirements: Python 3.10 or newer and a Rust toolchain (`cargo`). The Rust kernel has no external crates and is built once, on first use, into `~/.cache/metafax_agent` (override with `METAFAX_CACHE_DIR`).

```bash
pip install .
```

For the SCIP and Arb back ends and the test tools:

```bash
pip install -e ".[dev]"
```

Without `pyscipopt`, Z3 alone extracts the process conflicts.

---

## 5. Command line

A first run that needs no API key, using the offline scripted proposer:

```bash
metafax run --provider scripted --approve-assumptions --budget-usd 0.60 --workspace runs/bragg --directive "Design a 5-pair TiO2/SiO2 quarter-wave Bragg mirror on fused silica with reflectance R >= 0.95 across 1450-1650 nm under ±3 nm per-layer thickness tolerance, integrated with a 500 nm protective optical polymer layer (450 K). Default deposition is PECVD."
```

With the live provider (DeepSeek), set the key first:

```bash
export DEEPSEEK_API_KEY=your-key
```

```bash
metafax run --budget-usd 0.60 --workspace runs/bragg-live --directive directive.txt
```

Without `--approve-assumptions` the run stops after the free first cycle and lists the empirical priors. Approve them and continue:

```bash
metafax resume --workspace runs/bragg-live --approve-assumptions
```

| Command | What it does |
|---|---|
| `metafax run --directive TEXT_OR_FILE --workspace DIR --budget-usd N` | Seed, search and certify. Options: `--provider deepseek` or `scripted`, `--approve-assumptions`, `--packs DIR`, `--pricing FILE`, `--max-cycles N` |
| `metafax resume --workspace DIR` | Continue a paused, budget-exhausted or interrupted run. `--budget-usd` raises the cap, `--max-cycles` raises the cycle limit |
| `metafax audit --workspace DIR` | Offline re-verification of seals, ledger chain, frozen core, parity and verdict |
| `metafax status --workspace DIR` | Last checkpoint, spend and cache hit ratio |
| `metafax probe --workspace DIR --set NAME=VALUE --tolerance-nm N` | Free what-if on a certified design; requires a clean audit and writes nothing |
| `metafax spec --workspace DIR` | Write or refresh the unsealed `PROCESS_SPEC.md` |
| `metafax serve --projects-dir DIR` | Start the local web workspace (section 6) |

A directive may be plain English or a JSON object in the `InitLock` form (see `metafax_agent/schemas/metair.py`). The English reader is pattern-based: it extracts quantities it can read unambiguously and reports what is missing rather than guessing.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Certified (design, Pareto front, or exhausted search space) |
| 1 | Inconclusive, paused for assumption approval, or runtime error |
| 2 | Infeasibility proven |
| 3 | Budget exhausted, checkpoint saved |
| 4 | Stalled: no progress, circuit breaker |
| 5 | Refused by preflight, or invalid command or configuration |
| 6 | Integrity failure (seal, ledger or frozen core) |
| 7 | Toolchain failure |

Prices used for budgeting are in `metafax_agent/pricing.json`. Check them against your provider's current price list; override with `--pricing`.

---

## 6. Web workspace

```bash
metafax serve --projects-dir metafax_projects --open
```

The server listens on `http://127.0.0.1:8000/`. Options: `--provider deepseek` or `scripted` (offline, nothing is charged), `--pricing FILE`, `--packs DIR`, `--host`, `--port`. Each run is capped at 0.75 USD unless `METAFAX_WEB_MAX_RUN_USD` says otherwise; a smaller cap can be set per run in the composer.

The workspace has **no authentication**. Keep it on localhost. It serves every script, style and font itself, under a strict content security policy, and needs no build step.

### Starting a run

- **Run Verification** runs the directive with any structured fields you filled in (entry mode, physics domain, substrate, thermal ceiling, tolerance, budget). A field may add a requirement the directive left open; it may never contradict one. If the certifying design would rest on empirical priors, the run stops and lists them for approval.
- **Plan with Flash** asks the fast model to restate the task, ask clarifying questions and list every assumption. It costs money but never runs anything. **Approve Assumptions & Run** then approves exactly the list you saw. Editing any composer field afterwards discards that approval.
- Out-of-scope requests are refused for free, before a project is created.

### While it runs

The deck at the top shows the six search modes, the gap between the forward and reverse frontiers (zero means they have met), progress per cycle, prompt cache hit ratio, elapsed time, spend against the cap, and Pause and Stop. Resume keeps the run's own spend cap; a run that stopped on its cap offers a separate control to set a higher one. The processing log streams over server-sent events and survives a page reload without duplicated lines.

### Inspector tabs

| Tab | Content |
|---|---|
| Synthesis Dossier | The sealed dossier, its certified statement and the fabrication sequence as a flow of process steps |
| Process Spec | The unsealed build notes, marked as exploratory; optional model commentary is metered and labeled unverified |
| Frontier & Gap Log | Design families explored, the gap witnesses that were sent to the model, refutation certificates, billing and progress log |
| Pareto & Probe | The certified frontier of a Pareto run, or for other Bragg stacks a nominal sweep labeled as not certified; a free what-if form with nominal and interval results. Leaving the certified box is flagged `OUT_OF_CERTIFIED_DOMAIN` |
| Audit & Export | Live `metafax audit`, and downloads of the audit bundle, design IR and process sequence |

### Projects and commands

Each task is a project in the left rail (Ctrl+B hides it), with search, a verdict filter and undoable trash. The `@project` action sets what clicking a project does: **Auto** opens it, **Resume** continues its checkpoint, **Iterate** prefills a new task that refers to it, **Ask** prints what its ledger already says.

The command bar accepts `/status`, `/audit`, `/dossier`, `/spec`, `/log`, `/pareto`, `/probe` and `/export`. None of them calls a model.

---

## 7. Repository layout

Imports only go downward through six layers, enforced by `tests/test_import_dag.py`.

| Layer | Packages |
|---|---|
| 0 | `schemas/` (frozen contracts), `storage/` (BLAKE3 sealing, SQLite, manifest) |
| 1 | `sandbox/` (isolated SCIP, Z3 and Arb workers), `data_packs/` (sealed offline tables) |
| 2 | `hypo_verify/` (byte-locked core), `composition/`, `sim/` (including `sim/rust_runtime/`), `consistency/` |
| 3 | `governance/` (budget, refutation ledger, dual frontier, feedback, progress) |
| 4 | `control/` (preflight, context compiler, meta-controller, provider, pipeline) |
| 5 | `docs_writer/`, `cli.py`, `service/` (projects, runs, event stream), `web/` (FastAPI application) |

`static/` holds the browser workspace: plain HTML, CSS and JavaScript, with KaTeX and marked vendored under `static/vendor/`.

`hypo_verify/` is copied byte for byte from the sister project Biofax-Agent and is checked against `FROZEN_CORE.lock`. `docs/specs/` holds the reconciled build specification and pre-test results; `docs/blueprints/` holds the two design blueprints; `docs/audit/` holds verification reports.

---

## 8. Tests

```bash
cargo test --release --manifest-path metafax_agent/sim/rust_runtime/Cargo.toml
```

```bash
pytest tests/test_frozen_core.py tests/test_import_dag.py tests/test_domain_isolation.py -v
```

```bash
pytest -m "not live" -v
```

```bash
ruff check metafax_agent tests
```

```bash
for f in metafax_agent/static/*.js; do node --check "$f"; done
```

The live suite calls the real provider and spends money (hard ceiling of 2.50 USD for the whole matrix):

```bash
pytest -m live -v -s
```

The prompts, ledger and verdicts of the offline suite use a scripted proposer whose costs are modeled, not billed.

---

## License

See `LICENSE`.
