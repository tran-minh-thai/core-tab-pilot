# results-probe/colab-t4/ - preliminary runs on a Colab Tesla T4

These files were produced on a Google Colab `Tesla T4` between 2026-10-01 and 2026-10-04, when
that GPU was the declared measurement machine, and were then in `results/` (and the two analyses
in `results-invariant/`). On 2026-10-07 the supervisor made a Windows PC the measurement machine
and declared the Colab runs preliminary, so they were moved here unchanged. They are not
reportable numbers.

The paths recorded inside the files (manifests, `.done.json`, `integrity.json`) are the paths at
the time they were written, under `results/` and `results-invariant/`. The last commit with the
files at those paths is `9242e8b` on branch `m2-runners` (`65d2649` on `m1-foundation`).

- `rq1_M10_nq30/` - 40 of the 120 planned RQ1 campaign chunks (breast-w, diabetes, 7 of ilpd),
  code hash `07032a25...`
- `rq1_M10_nq30_nofp/` - the RQ1 plan on diabetes and blood-transfusion with TabPFN's
  fingerprint column off (36 chunks, `ABLATION.json`)
- `duplication_check_s{11,22,33}.json` - the context-doubling check on three seeds
- `resampling_check_M10_nq20_s20[_nofp]_*` - the bootstrap versus half-pool check, fingerprint
  column on and off
- `analysis/evidence/`, `analysis/rq1_analysis_nofp/` - the analyses of the above, as written on
  2026-10-04

The same runs are repeated on the measurement machine; these copies then give a cross-machine
comparison.
