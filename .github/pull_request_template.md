## What changed

## How I checked it
- [ ] `pytest -q` passes
- [ ] If the lexicon or tokenizer changed: indexes rebuilt (`scripts/04_build_indexes.py --overwrite`) and dev results re-run

## Test-set hygiene
- [ ] This PR does not use or look at test queries (unless it is the freeze PR)
