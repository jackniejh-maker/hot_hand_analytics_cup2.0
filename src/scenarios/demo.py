"""Real-data demo of the contrast engine.

Fits pre-registered components with their within-player-game permutation
null on the scenario stage panels in ``output/scenarios/`` and writes:

``demo_contrasts.csv``
    The :func:`scenarios.contrasts.results_table` rows of the components, plus
    ``seed``, ``seconds_total`` (observed fit and all draws) and the
    observed statistic, estimate and 95% display interval on the reported
    scale (``*_reported``: ``exp`` of the log-odds / log-rate value for
    binomial / poisson measures, unchanged SD units for gaussian ones).
``demo_null_draws.csv``
    One row per draw and one column per component id, as
    :func:`scenarios.contrasts.run_components` returns them, so row ``b`` is
    the same permutation in every column.
``demo_run.json``
    Seed, requested B, component ids, spec hash and runtimes.

The default components are the Scenario D primary ``any_touch`` component
and the secondary ``first_touch_hazard`` component (person-second panel with
``time_bin`` factors), both moderate vs reference. This is a demo of the
engine at small B; verdicts use the Holm families of ``scenarios.verdict``.

Run::

    python -m scenarios.demo                      # B = 200, DEFAULT_SEED
    python -m scenarios.demo --permutations 50 --seed 1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .contrasts import (
    DEFAULT_SEED,
    SHOT_PANEL,
    build_component_inputs,
    results_table,
    run_component,
)
from .coverage import OUTPUT_DIR
from .spec import COMPONENTS, MEASURE_REGISTRY, Component, spec_hash

DEMO_COMPONENT_IDS: Tuple[str, ...] = (
    "D.any_touch.moderate_vs_reference",
    "D.first_touch_hazard.moderate_vs_reference",
)
DEMO_PERMUTATIONS = 200
DEMO_CONTRASTS_CSV = "demo_contrasts.csv"
DEMO_NULL_DRAWS_CSV = "demo_null_draws.csv"
DEMO_RUN_JSON = "demo_run.json"
_EXP_FAMILIES = ("binomial", "poisson")


def components_by_id(component_ids: Sequence[str]) -> Tuple[Component, ...]:
    """The registry components with these ids, in the given order; unknown ids raise."""
    lookup: Mapping[str, Component] = {c.id: c for c in COMPONENTS}
    unknown = [cid for cid in component_ids if cid not in lookup]
    if unknown:
        raise KeyError(f"Unknown component ids {unknown}.")
    return tuple(lookup[cid] for cid in component_ids)


def reported_scale(table: pd.DataFrame) -> pd.DataFrame:
    """Add ``observed/estimate/ci_low/ci_high_reported``: exp for binomial/poisson, else unchanged."""
    out = table.copy()
    expo = out["family"].isin(_EXP_FAMILIES).to_numpy()
    for column in ("observed", "estimate", "ci_low", "ci_high"):
        values = out[column].to_numpy(dtype=float)
        out[f"{column}_reported"] = np.where(expo, np.exp(values), values)
    return out


def run_demo(
    component_ids: Sequence[str] = DEMO_COMPONENT_IDS,
    n_permutations: int = DEMO_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    output_dir: Union[str, os.PathLike] = OUTPUT_DIR,
    input_dir: Optional[Union[str, os.PathLike]] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the components on the panels in ``input_dir`` (default ``output_dir``) and write the demo files.

    Every component uses the same ``seed``, so draw ``b`` is the same
    permutation for each. Returns ``(contrasts, null_draws)`` as written.
    """
    components = components_by_id(component_ids)
    input_dir = output_dir if input_dir is None else input_dir
    panel_names = [SHOT_PANEL] + sorted({MEASURE_REGISTRY[c.measure].panel for c in components} - {SHOT_PANEL})

    def log(message: str) -> None:
        if verbose:
            print(message, flush=True)

    t0 = time.perf_counter()
    inputs = build_component_inputs(input_dir, panel_names=panel_names)
    load_seconds = time.perf_counter() - t0
    log(f"Loaded panels {panel_names} in {load_seconds:.1f} s.")

    results, columns, seconds = [], {}, []
    for component in components:
        log(f"{component.id}: fitting with B = {n_permutations}, seed {seed}.")
        start = time.perf_counter()
        result, draws = run_component(
            component, inputs, n_permutations=n_permutations, seed=seed,
            progress=(lambda done, total, _id=component.id: log(f"  {_id}: {done}/{total} draws")),
        )
        seconds.append(time.perf_counter() - start)
        results.append(result)
        columns[component.id] = draws if draws.size else np.full(n_permutations, np.nan)
        log(f"  status {result.status}, {seconds[-1]:.1f} s.")

    table = reported_scale(results_table(results))
    table["seed"] = int(seed)
    table["seconds_total"] = seconds
    null_draws = pd.DataFrame(columns, index=pd.RangeIndex(n_permutations, name="draw"))

    os.makedirs(output_dir, exist_ok=True)
    table.to_csv(os.path.join(output_dir, DEMO_CONTRASTS_CSV), index=False)
    null_draws.to_csv(os.path.join(output_dir, DEMO_NULL_DRAWS_CSV))
    run_info = {
        "task": "8.7",
        "seed": int(seed),
        "n_permutations_requested": int(n_permutations),
        "components": list(component_ids),
        "anomaly": inputs.anomaly,
        "population": inputs.population,
        "spec_hash": spec_hash(),
        "load_seconds": round(load_seconds, 3),
        "seconds_total": {cid: round(s, 3) for cid, s in zip(component_ids, seconds)},
        "seconds_per_draw": {
            r.component: (None if math.isnan(r.seconds_per_draw) else round(r.seconds_per_draw, 4))
            for r in results
        },
        "files": [DEMO_CONTRASTS_CSV, DEMO_NULL_DRAWS_CSV],
    }
    with open(os.path.join(output_dir, DEMO_RUN_JSON), "w", encoding="utf-8") as handle:
        json.dump(run_info, handle, indent=2)
        handle.write("\n")
    log(f"Wrote {DEMO_CONTRASTS_CSV}, {DEMO_NULL_DRAWS_CSV} and {DEMO_RUN_JSON} to {output_dir}.")
    return table, null_draws


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--permutations", type=int, default=DEMO_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--components", nargs="+", default=list(DEMO_COMPONENT_IDS))
    args = parser.parse_args(argv)
    run_demo(args.components, args.permutations, args.seed, args.output_dir, args.input_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
