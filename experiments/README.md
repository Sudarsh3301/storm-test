# Experiments

These are the tests behind [the results](../docs/results.md), most of them ideas that we tried and left out. Storm Test does not need them.

They are kept as a record. They expect datasets, models and case files that are not in this repository, and paths from the author's computer. Run them from the main folder, with `PYTHONPATH=.`

| Files | Question | Answer |
| --- | --- | --- |
| `prepare.py`, `first_check.py`, `baselines_cpu.py`, `baseline_recipe.py` | Can a language-inference model see a missing contract clause? | First tests, on ContractNLI |
| `prepare_briefs.py`, `delete_test.py` | Can a model see that a part of a brief was deleted? | First tests, on BriefMe |
| `matter_test.py`, `storm.py`, `scan_score.py`, `quotes.py` | Can a small open model find the gaps? | Weaker than Jev |
| `missing_test.py` | Does the small model see that 1 fact is deleted? | 42 of 86. Not a strong result |
| `nli_test.py` | Can language-inference models rank the record? | 42% and 46%, against 65% for Jev |
| `merge_test.py`, `probe_*.py`, `WEIGHT_EDIT_DESIGN.md` | Can we edit or train a small model to do it better? | 73%, against 77% for Jev. We stopped |
