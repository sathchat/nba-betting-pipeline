# Historical odds normalization contract

The `normalize-odds` command accepts raw The Odds API historical snapshot JSON
(top-level `timestamp` and `data`) or standardized side-quote CSV.

Required columns in the normalized CSV:

| Column | Type | Meaning |
|---|---|---|
| `provider_event_id` | text | Provider's game identifier, never NBA game ID |
| `home_team` | text | Provider's full home team name |
| `away_team` | text | Provider's full away team name |
| `commence_time_utc` | UTC ISO8601 | Provider's scheduled start |
| `snapshot_time_utc` | UTC ISO8601 | Historical observed snapshot timestamp |
| `quote_last_update_utc` | UTC ISO8601 | Market/book price's latest change time |
| `bookmaker` | lowercase text | `draftkings`, etc. |
| `market` | enum | `h2h`, `spreads`, `totals` |
| `selection` | enum | `home`/`away` or `over`/`under` |
| `line` | float/blank | Negative handicap for favorite; total threshold; blank for h2h |
| `american_odds` | numeric | -110, 100, 155, -180, etc. |

For spread markets, the `line` is **selection-specific**: home `-5.5` pairs
with away `+5.5`. Totals over `225.5` pairs with under `225.5`.

One event joins the NBA historical game by canonical home/away team and by
commence_time within 4 hours of stored Eastern-converted start. Events
matching multiple games are rejected. Manual alias lists are reviewed,
never selected based on realized return.

For an observation to be eligible 60 minutes before start, the entire
same-book, same-snapshot two-outcome market must be observed at most 15min
before that decision point and both sides updated within 120min. No quote
may arrive after decision time. The maximum quote age and observation gap
must be disclosed in the report.

**Known issue to confirm**: whether source `gameDateTimeEst` represents
America/New_York local time for every historical season. Verify a matched
sample before using archived prices.
