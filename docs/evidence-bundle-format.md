# Local evidence bundle: integrity layer

`data.evidence.load_bundle(Path(...))` reads `manifest.json` and five local JSON
record arrays: `prices`, `options`, `trial_revisions`, `pdufa_revisions`, and
`universe_history`. The manifest has integer `schema_version: 1` and a `files`
object mapping each name to `path` (relative filename) and `sha256` (lowercase
hex digest of exact file bytes). Additional manifest metadata is preserved.

Files must be distinct regular files inside the bundle, without symlink paths.
Absolute paths, parent traversal, missing files, checksum mismatches, duplicate
JSON keys, nonstandard numbers and non-object records are rejected with a
sanitized error. No pickle deserialization or network access occurs.

The result exposes the five record lists, the original manifest, and
`manifest_hash`. Empty arrays are allowed at this loading stage; they do not
prove zero events or adequate coverage. The object intentionally has no `ready`
flag. Checksums identify bytes, not whether their contents are true.

This is only the first layer of the approved evidence workflow. A subsequent
audit must validate provider URLs, retrieved/publication times, source scope,
pagination completeness, per-period coverage, revision uniqueness, field
schemas and trading-session cutoffs before training or daily predictions.
Do not feed a merely loaded bundle directly into production training.

The loader assumes bundle files are not concurrently replaced while loading;
it is not an isolation boundary against a malicious local process. Raw evidence
and credentials must remain outside version control. Tests use temporary,
synthetic records; no real training or backtest is implied.
