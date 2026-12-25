"""Isolated SCIP worker: feasibility MILP with minimal IIS extraction (SCIP 10.x API)."""

from __future__ import annotations

import json
import sys
from typing import Any

from metafax_agent.sandbox.limits import ResourceLimits
from metafax_agent.sandbox.runner import run_isolated_worker


def _handle_request(req: dict[str, Any]) -> dict[str, Any]:
    try:
        import pyscipopt
    except ImportError:
        return {"status": "UNAVAILABLE", "detail": "pyscipopt not installed; Z3 MUS is the only prover"}

    m = pyscipopt.Model("metafax_process_dag")
    m.hideOutput()
    variables: dict[str, Any] = {}
    for v in req["variables"]:
        variables[v["name"]] = m.addVar(name=v["name"], vtype=v.get("vtype", "B"), lb=v.get("lb", 0.0), ub=v.get("ub", 1.0))
    for c in req["constraints"]:
        expr = pyscipopt.quicksum(float(k) * variables[n] for n, k in c["terms"].items())
        rhs = float(c["rhs"])
        sense = c["sense"]
        m.addCons(expr <= rhs if sense == "<=" else expr >= rhs if sense == ">=" else expr == rhs, name=c["name"])
    m.optimize()
    status = m.getStatus()
    version = str(m.version())
    if status == "optimal":
        return {"status": "FEASIBLE", "scip_version": version}
    if status != "infeasible":
        return {"status": "INCONCLUSIVE_UNVERIFIED", "detail": f"SCIP status={status}", "scip_version": version}
    try:
        # SCIP 10: the IIS object has no getConss(); the irreducible system is its sub-SCIP.
        iis = m.generateIIS()
        names = sorted(c.name for c in iis.getSubscip().getConss())
        irreducible = bool(iis.isSubscipIrreducible())
    except Exception as exc:  # noqa: BLE001 - fail closed, never substitute "all constraints"
        return {"status": "INFEASIBLE", "iis_constraints": [], "irreducible": False, "detail": str(exc), "scip_version": version}
    return {"status": "INFEASIBLE", "iis_constraints": names, "irreducible": irreducible, "scip_version": version}


def solve_feasibility(
    variables: list[dict[str, Any]], constraints: list[dict[str, Any]], limits: ResourceLimits | None = None
) -> dict[str, Any]:
    return run_isolated_worker(
        "metafax_agent.sandbox.scip_worker", {"variables": variables, "constraints": constraints}, limits=limits
    )


if __name__ == "__main__":
    sys.stdout.write(json.dumps(_handle_request(json.loads(sys.stdin.read()))))
