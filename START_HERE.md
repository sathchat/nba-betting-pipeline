# Start here: 3-market NBA research add-on

**Nothing in this bundle alters the existing `src/` code or your database.**
The historical odds demo JSON is fake and is test-only. No API calls occur
unless you explicitly request paid fetching.

## Extract

Unzip `nba_market_lab.zip` into the existing project root:

`C:\Users\sathv\nba-betting-pipeline`

After extracting you should have:

- `market_lab/` (new Python package)
- `scripts/run_market_lab.py` (new CLI entry point)
- `tests/test_*.py` (unit tests)
- `requirements-market-lab.txt` (dependencies)
- `CURSOR_AUDIT_PROMPT.md` (first Cursor prompt)
- `README.md` and `RESEARCH_PROTOCOL.md`

If files with those names already exist, **do not overwrite them**; review
and merge intentionally. Keep your current `src/` scripts and `nba.duckdb`.

## Commands — run from project root in Cursor's PowerShell terminal

```powershell
cd C:\Users\sathv\nba-betting-pipeline
python -m pip install -r requirements-market-lab.txt
python -m pytest -q tests
python scripts\run_market_lab.py inspect --db data\nba.duckdb
```

**Pause after `inspect`.** Confirm feature counts and schema compatibility
using `CURSOR_AUDIT_PROMPT.md`. This bundle was unit-tested, but was **not**
verified against your local DuckDB file because it was not accessible here.

Once that audit passes, run a small model smoke test:

```powershell
python scripts\run_market_lab.py run --db data\nba.duckdb --groups v3 --n-estimators 15 --last-report 2020 --out data\results\market_lab_smoke
```

After the smoke test, the full development model comparison:

```powershell
python scripts\run_market_lab.py run --db data\nba.duckdb --groups v3 core --out data\results\market_lab
```

**Without real pregame historical odds, this measures predictive quality
only. It cannot determine a profitable betting market.** See README for the
odds pilot, market comparison, settlement, reporting and research limits.

## Suggested next interaction

Paste the terminal output from `inspect` and the Cursor Audit Prompt's
findings here. We can apply only the necessary schema fixes before training.
