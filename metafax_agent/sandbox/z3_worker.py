"""Isolated single-thread Z3 worker: QF_LIA / QF_LRA feasibility with deletion-minimized unsat core (MUS)."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from typing import Any

from metafax_agent.sandbox.limits import ResourceLimits
from metafax_agent.sandbox.runner import run_isolated_worker


def _handle_request(req: dict[str, Any]) -> dict[str, Any]:
    import z3

    z3.set_param("parallel.enable", False)
    z3.set_param("sat.random_seed", 0)
    z3.set_param("smt.random_seed", 0)

    def rat(x: float) -> Any:
        f = Fraction(str(x))
        return z3.RealVal(f"{f.numerator}/{f.denominator}")

    integral = all(v.get("vtype", "B") != "C" for v in req["variables"])
    zvars = {v["name"]: (z3.Int if integral else z3.Real)(v["name"]) for v in req["variables"]}
    named: dict[str, Any] = {}
    for v in req["variables"]:
        zv = zvars[v["name"]]
        if v.get("lb") is not None:
            named[f"lb_{v['name']}"] = zv >= (int(v["lb"]) if integral else rat(v["lb"]))
        if v.get("ub") is not None:
            named[f"ub_{v['name']}"] = zv <= (int(v["ub"]) if integral else rat(v["ub"]))
    for c in req["constraints"]:
        expr = z3.Sum([(int(k) if integral else rat(k)) * zvars[n] for n, k in c["terms"].items()])
        rhs = int(c["rhs"]) if integral else rat(c["rhs"])
        named[c["name"]] = expr <= rhs if c["sense"] == "<=" else expr >= rhs if c["sense"] == ">=" else expr == rhs

    def unsat(names: list[str]) -> bool:
        s = z3.Solver()
        for n in names:
            s.add(named[n])
        res = s.check()
        if res == z3.unknown:
            raise RuntimeError("z3 returned unknown")
        return res == z3.unsat

    logic = "QF_LIA" if integral else "QF_LRA"
    order = sorted(named)
    if not unsat(order):
        return {"status": "SAT", "logic": logic}
    core = list(order)
    for name in order:
        trial = [n for n in core if n != name]
        if unsat(trial):
            core = trial
    return {"status": "UNSAT", "unsat_core": core, "logic": logic, "z3_version": z3.get_version_string()}


def solve_mus(
    variables: list[dict[str, Any]], constraints: list[dict[str, Any]], limits: ResourceLimits | None = None
) -> dict[str, Any]:
    return run_isolated_worker(
        "metafax_agent.sandbox.z3_worker", {"variables": variables, "constraints": constraints}, limits=limits
    )


if __name__ == "__main__":
    sys.stdout.write(json.dumps(_handle_request(json.loads(sys.stdin.read()))))
