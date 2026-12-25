"""`metafax` command line. Exit codes follow VERIFIED_METAFAX_PRETEST_SPEC.md section 2.3."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click

from metafax_agent.control.deepseek_provider import DeepSeekProvider, load_pricing
from metafax_agent.control.live_pipeline import DEFAULT_MAX_CYCLES, resume_pipeline, run_pipeline
from metafax_agent.control.llm_two_stage import ProbeRequest, ProbeResponse, ScriptedProvider
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace, require_workspace
from metafax_agent.docs_writer.process_spec import write_spec
from metafax_agent.docs_writer.progress_log import append_log
from metafax_agent.docs_writer.synthesis_dossier import DOSSIER_NAME, STATE_DB_NAME, publish
from metafax_agent.governance.budget_governor import usage_totals
from metafax_agent.governance.design_space import apply_proposal, tunable_parameters
from metafax_agent.schemas.errors import ConfigError, MetafaxError
from metafax_agent.schemas.exit_codes import MetafaxExitCode
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.schemas.search import LocalProbeProposal
from metafax_agent.sim.evaluate import evaluate_physics
from metafax_agent.sim.process_dag import verify_process
from metafax_agent.storage.state_db import StateDB

PROVIDERS = ("deepseek", "scripted")


class LazyDeepSeek:
    """Build the live client at the first probe, so zero-token verdicts need no API key."""

    name = "deepseek"

    def __init__(self, budget: Any, pricing: str | None) -> None:
        self._args = (budget, pricing)
        self._client: DeepSeekProvider | None = None

    def _get(self) -> DeepSeekProvider:
        if self._client is None:
            budget, pricing = self._args
            self._client = DeepSeekProvider(budget, pricing_path=pricing, progress=_say)
        return self._client

    def propose(self, request: ProbeRequest) -> ProbeResponse:
        return self._get().propose(request)

    def repair(self, request: ProbeRequest, bad: str, error: str) -> ProbeResponse:
        return self._get().repair(request, bad, error)


def _say(message: str) -> None:
    click.echo(message, err=True)


def _factory(provider: str, pricing: str | None):
    if provider == "scripted":  # costs are modeled from pricing.json so budget governance runs offline
        return lambda budget, packs: ScriptedProvider(packs, budget, load_pricing(pricing).models)
    return lambda budget, _packs: LazyDeepSeek(budget, pricing)


def _read_directive(value: str) -> str:
    try:
        path = Path(value)
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        if Path(value[:200]).suffix in (".txt", ".md", ".json"):
            raise ConfigError(f"cannot read directive file: {exc}") from exc
    return value


def _finish(action: str, workspace: str, outcome: Any) -> None:
    publish(workspace)
    with StateDB(Path(workspace) / STATE_DB_NAME) as db:
        spent = db.billing_total_usd()
        provider = (db.get_metadata("provider") or {}).get("name")
    append_log(workspace, action, outcome.record, spent)
    click.echo(f"verdict: {outcome.verdict}")
    click.echo(f"cycles: {outcome.record['cycles']}")
    click.echo(f"settled_usd: {spent:.6f}" + (" (modeled; no provider charged)" if provider == "scripted" else ""))
    click.echo(f"dossier: {Path(workspace) / DOSSIER_NAME}")
    if outcome.record["note"]:
        click.echo(f"note: {outcome.record['note']}")
    sys.exit(outcome.exit_code)


@click.group()
def cli() -> None:
    """Falsification-first verifier and dual-frontier search for architected metamaterials."""


@cli.command()
@click.option("--directive", required=True, help="Plain-English or JSON directive, or a file holding one.")
@click.option("--workspace", required=True, type=click.Path(file_okay=False))
@click.option("--budget-usd", required=True, type=click.FloatRange(min=0.0))
@click.option("--provider", type=click.Choice(PROVIDERS), default="deepseek", show_default=True)
@click.option("--approve-assumptions", is_flag=True, help="Accept the empirical data-pack priors.")
@click.option("--packs", type=click.Path(exists=True, file_okay=False), help="Alternative sealed data pack directory.")
@click.option("--pricing", type=click.Path(exists=True, dir_okay=False), help="Alternative pricing.json.")
@click.option("--max-cycles", type=click.IntRange(min=1), default=DEFAULT_MAX_CYCLES, show_default=True)
def run(directive, workspace, budget_usd, provider, approve_assumptions, packs, pricing, max_cycles) -> None:
    """Seed, probe and certify one directive."""
    pricing = str(Path(pricing).resolve()) if pricing else None
    outcome = run_pipeline(
        _read_directive(directive), workspace, budget_usd=budget_usd, provider_factory=_factory(provider, pricing),
        approve_assumptions=approve_assumptions, packs_dir=packs, max_cycles=max_cycles, progress=_say,
        provider_info={"name": provider, "pricing": pricing})
    _finish("run", workspace, outcome)


@cli.command()
@click.option("--workspace", required=True, type=click.Path(file_okay=False))
@click.option("--approve-assumptions", is_flag=True)
@click.option("--budget-usd", type=click.FloatRange(min=0.0), help="Raise the cap of a budget-exhausted run.")
@click.option("--provider", type=click.Choice(PROVIDERS), help="Defaults to the provider of the original run.")
@click.option("--pricing", type=click.Path(exists=True, dir_okay=False))
def resume(workspace, approve_assumptions, budget_usd, provider, pricing) -> None:
    """Continue a paused, exhausted or interrupted run without re-buying completed calls."""
    require_workspace(workspace)
    with StateDB(Path(workspace) / STATE_DB_NAME) as db:
        saved = db.get_metadata("provider") or {"name": "deepseek", "pricing": None}
    provider, pricing = provider or saved["name"], pricing or saved["pricing"]
    outcome = resume_pipeline(
        workspace, provider_factory=_factory(provider, pricing), approve_assumptions=approve_assumptions,
        budget_usd=budget_usd, progress=_say)
    _finish("resume", workspace, outcome)


@cli.command()
@click.option("--workspace", required=True, type=click.Path(file_okay=False))
def audit(workspace) -> None:
    """Re-verify every seal, the billing chain, parity and the certified verdict offline."""
    summary = audit_workspace(workspace)
    click.echo("audit: CLEAN")
    for key, value in summary.items():
        click.echo(f"{key}: {value}")


@cli.command()
@click.option("--workspace", required=True, type=click.Path(file_okay=False))
def status(workspace) -> None:
    """Show the last checkpoint of a run."""
    root = require_workspace(workspace)
    with StateDB(root / STATE_DB_NAME) as db:
        record, budget, totals = db.get_metadata("outcome"), db.get_metadata("budget") or {}, usage_totals(db)
        checkpoint = db.latest_checkpoint()
    click.echo(f"verdict: {record['verdict'] if record else 'IN_PROGRESS_OR_INTERRUPTED'}")
    click.echo(f"cycle: {checkpoint['cycle'] if checkpoint else 0}")
    click.echo(f"mode: {checkpoint['mode'] if checkpoint else '-'}")
    click.echo(f"settled_usd: {totals['settled_usd']:.6f} of {budget.get('cap_usd', 0):.2f}")
    click.echo(f"cache_hit_ratio: {totals['cache_hit_ratio']:.4f}")
    for branch in (record or {}).get("branches", []):
        click.echo(f"family {branch['family_id']}: {branch['status']} d={branch['distance']:.4f}")


@cli.command()
@click.option("--workspace", required=True, type=click.Path(file_okay=False))
@click.option("--set", "settings", multiple=True, metavar="NAME=VALUE", help="New value of a tunable parameter.")
@click.option("--operator", "operators", multiple=True, help="Substitute a process operator (at most 2).")
@click.option("--tolerance-nm", type=click.FloatRange(min=0.0), help="Override the absolute thickness tolerance.")
@click.option("--tolerance-rel", type=click.FloatRange(min=0.0), help="Override the relative thickness tolerance.")
def probe(workspace, settings, operators, tolerance_nm, tolerance_rel) -> None:
    """Zero-token what-if on the certified design. Requires a clean audit; writes nothing."""
    audit_workspace(workspace)
    with StateDB(Path(workspace) / STATE_DB_NAME) as db:
        record, run_meta = db.get_metadata("outcome"), db.get_metadata("run")
    if not record["certified"]:
        raise ConfigError(f"no certified design to probe (verdict {record['verdict']})")
    packs = DataPacks(run_meta.get("packs_dir"))
    lock = InitLock.model_validate(run_meta["init_lock"])
    ir = MetaIR.model_validate(record["certified"]["ir"])
    base = {"proposal_id": "probe", "target_kind": "NEAR_FEASIBLE_BRANCH", "target_id": "probe",
            "expected_gap_axis_closed": "TOLERANCE_MARGIN_GAP", "falsifiable_prediction": "what-if"}
    try:
        if operators:
            ir = apply_proposal(ir, LocalProbeProposal(
                **base, edit_operation="SUBSTITUTE_OPERATOR", new_operator_ids=operators), lock, packs)
        for item in settings:
            name, _, value = item.partition("=")
            current = tunable_parameters(ir, lock)
            if name not in current or not value:
                raise ConfigError(f"'{item}': tunable parameters are {sorted(current)}")
            ir = apply_proposal(ir, LocalProbeProposal(
                **base, edit_operation="TUNE_UNIT_CELL_PARAMS",
                parameter_deltas={name: float(value) - current[name]}), lock, packs)
    except MetafaxError:
        raise
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    overrides = {k: v for k, v in (("tol_abs_nm", tolerance_nm), ("tol_rel", tolerance_rel)) if v is not None}
    probe_lock = InitLock.model_validate({**lock.model_dump(), **overrides})
    process, physics = verify_process(ir, packs), evaluate_physics(ir, probe_lock, packs)
    certified = process.status == "FEASIBLE" and physics.status == "CERTIFIED"
    click.echo(f"probe: {'CERTIFIES' if certified else 'DOES NOT CERTIFY'} (zero tokens, nothing written)")
    click.echo(f"process: {process.status} peak {process.t_peak_k:g} K")
    for conflict in process.conflicts[:4]:
        click.echo(f"conflict: {conflict.name} required {conflict.required:g} achievable {conflict.achievable:g}")
    for r in physics.results:
        bound = "-" if r.certified_bound is None else f"{r.certified_bound:.6f}"
        click.echo(f"{r.name}: {r.status} nominal {r.nominal:.6f} bound {bound} required {r.comparator} {r.threshold:g}")
    if physics.certificate is not None:
        click.echo(f"reason: {physics.certificate.causal_brief}")
    sys.exit(0 if certified else int(MetafaxExitCode.INCONCLUSIVE_OR_RUNTIME))


@cli.command()
@click.option("--workspace", required=True, type=click.Path(file_okay=False))
def spec(workspace) -> None:
    """Write or refresh the unsealed PROCESS_SPEC.md."""
    require_workspace(workspace)
    click.echo(f"wrote {write_spec(workspace)} (unsealed)")


def main(argv: list[str] | None = None) -> None:
    try:
        cli.main(args=argv, prog_name="metafax", standalone_mode=False)
    except click.exceptions.Exit as exc:
        sys.exit(exc.exit_code)
    except click.ClickException as exc:
        exc.show()
        sys.exit(int(MetafaxExitCode.PREFLIGHT_REFUSED_OR_CLI))
    except click.Abort:
        sys.exit(int(MetafaxExitCode.INCONCLUSIVE_OR_RUNTIME))
    except MetafaxError as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(int(exc.exit_code))


if __name__ == "__main__":
    main()
