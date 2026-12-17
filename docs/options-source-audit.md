# XLV options source audit — 2026-12-17

Reviewed official source: https://www.cboe.com/markets/us/options/market-statistics/daily

The rendered daily summary lists aggregate equity/ETP statistics and named index
products. It does not establish the former adapter's assumed six-column,
individual-XLV CSV schema. This review does not prove that no free XLV source
exists elsewhere, nor establish historical coverage from 2015 through 2024.

The unverified adapter is disabled: `get_xlv_put_call_ratio` reports unavailable
without network requests. Aggregate ETP ratios, current option-chain snapshots,
and a neutral 1.0 must not substitute for historical XLV observations.

`parse_xlv_put_call` accepts a **project-local normalized contract**, not a
provider file format: `date,symbol,calls,puts`. It selects exactly one XLV row
for the requested ISO session date and computes puts/calls from finite,
nonnegative whole contract counts, with strictly positive calls. Duplicate
columns/observations and missing schema are rejected. Tests use synthetic data.

Still required before real training: a verified free acquisition source,
exchange scope consistent across dates, historical coverage, source hashes,
and observation availability timestamps to prevent look-ahead. This parser
alone does not certify point-in-time eligibility. No trained model, actual
backtest performance, or successful daily forecast is delivered by this change.
