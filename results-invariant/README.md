# results-invariant/ - machine-independent artifacts

Quantities that do not depend on the machine, the GPU or the wall clock: dataset
identifiers, counts, and anything derived purely from the data. These may be produced on
any machine and compared byte for byte across machines.

Files here must never contain a timing column.

- `locked_datasets.json` - the frozen OpenML-CC18 selection, written once by
  `python -m scripts.lock_datasets` and not changed afterwards.
