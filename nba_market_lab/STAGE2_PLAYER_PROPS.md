# Phase 2 — player props (intentionally not mixed into Phase 1)

## Why separate?

Player props have a different unit of observation and many more opportunities
per NBA game, which creates severe dependence and multiple-testing problems.
Historical NBA player records alone DO NOT establish bettable prop lines.
Some players are DNP/inactive; settlement may depend on book-specific rules.

## Phase 2 plan

1. Obtain timestamped historical standard line/odds for player points,
   rebounds, assists, threes, PRA, and optionally minutes. Most historical
   player-prop feeds begin substantially later than main-game markets.
2. Join by stable player ID, canonical team, game ID, official start and
   snapshot time. Audit renamed teams, trades, changed jersey numbers and
   ambiguous same-name players. NEVER fuzzy-match ambiguous names silently.
3. Create feature snapshots at 60 minutes before game start: prior games,
   player usage, rest, season/last-3/7/15 form, minutes participation chance,
   projected active/inactive state from genuinely timestamped injury sources,
   opponent defense and team usage competition. Participation conditional on
   prior minutes is a known bias in our existing projected rotation work.
4. Model **probability of appearance**, **minutes conditional on playing**,
   and production per minute/possession, then derive the distribution of the
   player statistic. Use a hurdle or count model where appropriate and test
   discrete pushes under player-specific bookmaker settlement rules.
5. Cluster uncertainty by game, team and player; analyze available prop
   opportunities separately from game-level odds. If selecting among 30+
   players each night, adjust for multiple-testing and limits.
6. Establish completely separate walk-forward years and a reserved holdout;
   do not retrospectively merge per-player props into the game-market rank.

Player props can only be added to a cross-market comparison once coverage,
execution timing, calibration, settlement, and opportunity exposure are
comparable. Do not treat props as 'free extra chances' to find wins.
