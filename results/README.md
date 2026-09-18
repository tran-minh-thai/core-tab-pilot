# results/ - reportable numbers

Machine-dependent measurements (wall-clock timings, throughput) produced under
`PRESET="confirmatory"` on the designated measurement machine.

This directory is empty until such a run has been made. Nothing here yet: the only run so
far was exploratory and lives in `results-probe/`.

Every file here must be accompanied by a `run_meta.json` written by `tools/run_manifest.py`
recording the commit, the working-tree state, the environment and the input checksums.
A result without a manifest is not used.
