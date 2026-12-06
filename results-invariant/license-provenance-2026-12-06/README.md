# Provenance of the W-Araucana code against the released AraucanaXAI code (2026-12-06)

Question: does `src/waraucana_orig.py` (or `src/surrogate.py`, or the group notebook it was lifted
from) contain code copied from AraucanaXAI, whose MIT licence would require keeping its notice?

Sources compared (`SOURCES.txt`): the GitHub repository `bmi-labmedinfo/araucana-xai` (16 Python
files and notebooks with code) and the PyPI wheel `araucanaxai` 0.9.4.

Result (`output.txt`, produced by `compare_with_araucanaxai.py`):

| code | non-trivial lines equal | token 8-grams shared | shape 8-grams shared |
|---|---|---|---|
| `src/waraucana_orig.py` | 0/68 | 0.000 | 0.299 |
| `src/surrogate.py` | 0/57 | 0.004 | 0.298 |
| group notebook | 6/539 (all `plt.show()` / `plt.tight_layout()`) | 0.006 | 0.236 |
| baseline `src/context.py` (unrelated) | 0/38 | 0.000 | 0.278 |
| baseline `src/metrics.py` (unrelated) | 0/68 | 0.002 | 0.219 |

The shape overlap of the W-Araucana code lies at the level of the unrelated baselines.

The comparison can see copying:
- Control: AraucanaXAI `utils.py` with every identifier renamed reaches shape 1.0.
- Injection: one AraucanaXAI function pasted into `src/waraucana_orig.py` raises the counts to
  17/85 non-trivial lines and 0.203 of token 8-grams.

Conclusion: no AraucanaXAI code was found in this repository's W-Araucana code, so no third-party
notice is required. The method is credited to its authors by citation.
