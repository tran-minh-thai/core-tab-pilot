# results/ - reportable numbers

Numbers that may appear in the thesis and its article, produced on the project's measurement
machine: the supervisor's Windows PC (decided 2026-10-07), whose environment (GPU, torch, CUDA,
Python, NVIDIA driver) is locked in `config.MEASUREMENT_ENV` from the `MEASUREMENT_MACHINE.json` it
wrote. Until it is locked every run into this tree is refused.
`scripts/run_rq1.py` and the other reportable runners refuse to write here from any other GPU, and
a stand-in model or a `--probe` run always writes to `results-probe/` instead. The earlier Colab
Tesla T4 runs are preliminary and live in `results-probe/colab-t4/`.

- `rq1_M<M>_nq<queries>/` - the RQ1 campaign: one JSONL file and one `.done.json` per chunk
  (dataset, seed, condition). Each `.done.json` records the checksums of its file, of the dataset
  table and of the code, and the wall time of the chunk (timings are allowed in this tree only).
  Each invocation adds its own `run_meta_rq1_<UTC time>.json`; `COMPLETE.json` appears once every
  planned chunk is done.

A result without its manifest and checksums is not used.
