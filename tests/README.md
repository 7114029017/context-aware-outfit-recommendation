# tests

Checks that need no GPU, one program per file, by area of `src/`. Each prints `[PASS]`, `[FAIL]` or `[SKIP]` with the
reason, and exits 0 when nothing failed:

```bash
for t in tests/*/test_*.py; do python "$t" || echo "FAILED: $t"; done
```

Some checks need a data folder (`TORS_DATA_DIR=runs/dataprep_v1_clofix`) or the published run and are skipped
without them. `repo/test_code_quality.py` checks the code (copies, dead code, layouts, names, options, sizes, text);
`repo/test_docs.py` checks that the generated documents match the code and the published run, and that the licence
files and the citation file name the same authors. `helpers.py` holds the shared functions.
