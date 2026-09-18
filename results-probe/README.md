# results-probe/ - exploratory numbers, NOT reportable

Everything in this directory was produced under `PRESET="probe"`: a reduced configuration
(1 seed, Nq=15, M=10) run on a free-tier T4. Its only purpose was to decide whether the
full run was worth committing to.

**Do not cite any number from this directory.** Reportable numbers are produced under
`PRESET="confirmatory"` and land in `results/`.

## Provenance of the files currently here

These files were produced before the run-manifest tooling existed, so they carry **no
commit hash, no environment record and no data checksum**. They cannot be traced back to a
specific revision of the code, and they are kept only as a record that the pipeline ran.

Two of them also predate changes to the code in this repository and **cannot be reproduced
by the current sources**:

| file | why it no longer matches the code |
|------|-----------------------------------|
| `pilot_a_11.json` | missing the `pred_prob_std` and `query_confidence` fields that `stability_per_query` now emits |
| `pilot_b_11.json` | uses the flat `waraucana_V2_weighted` / `baseline_V1_unweighted` layout; `run_pilot_b.py` now writes a `by_frac` sweep |
| `g0_report.json`  | aggregated from the two files above |
| `timing_probe.json` | schema still current, but measured before the KV cache was enabled, so the timings are an over-estimate |

Re-running the probe with the current code will overwrite these with files that do carry a
manifest.
