# Validation report

Validation performed before packaging:

```text
python -m compileall -q src scripts tests
pytest -q
```

Result:

```text
7 passed
```

The numerical reproduction script produced:

```text
Fixed DCS      Pearson 0.422822  Spearman 0.399300
ADCS-Pearson   Pearson 0.596279  Spearman 0.248687
ADCS-Spearman  Pearson 0.279021  Spearman 0.661998
```

These values reproduce the reported rounded results.
