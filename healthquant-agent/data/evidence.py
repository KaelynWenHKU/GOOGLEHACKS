"""Load local JSON evidence with integrity checks, without certifying provenance.

A successful load only establishes file identity and containment. Coverage,
publication times, revision uniqueness and provider provenance must still be
validated before any bundle can be declared ready for training.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass
class EvidenceBundle:
    """Raw records and their manifest; deliberately has no training-ready flag."""

    prices: list
    options: list
    trial_revisions: list
    pdufa_revisions: list
    universe_history: list
    manifest: dict
    manifest_hash: str


KINDS = ('prices', 'options', 'trial_revisions', 'pdufa_revisions', 'universe_history')


def _unique_object(pairs):
    """Reject ambiguous JSON objects rather than silently keeping the last key."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _decode(payload):
    def invalid_constant(value):
        raise ValueError('Nonstandard JSON number')
    return json.loads(payload, object_pairs_hook=_unique_object,
                      parse_constant=invalid_constant)


def _local_file(root, relative):
    """Resolve only regular files contained in this bundle, with no symlinks."""
    if not isinstance(relative, str):
        raise ValueError('Invalid path')
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Invalid path')
    candidate = root
    for part in path.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError('Symlink not permitted')
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('Invalid file')
    return resolved


def load_bundle(path: Path) -> EvidenceBundle:
    """Read a v1 manifest and five hashed JSON record arrays from a local folder.

    Manifest ``files`` maps each KINDS entry to ``path`` and hexadecimal
    ``sha256``. Hash the same bytes that are decoded, so parsing does not reread
    a potentially changed file. No pickle or remote URL is ever loaded.
    All errors are sanitized because paths/payloads can contain secrets.
    """
    try:
        root = Path(path).resolve(strict=True)
        payload = _local_file(root, 'manifest.json').read_bytes()
        manifest = _decode(payload)
        if type(manifest['schema_version']) is not int or manifest['schema_version'] != 1:
            raise ValueError('Unsupported schema')
        records = {}
        seen = set()
        for kind in KINDS:
            entry = manifest['files'][kind]
            source = _local_file(root, entry['path'])
            if source in seen:
                raise ValueError('Reused evidence file')
            seen.add(source)
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry['sha256']:
                raise ValueError('Hash mismatch')
            values = _decode(raw)
            if not isinstance(values, list) or not all(isinstance(row, dict) for row in values):
                raise ValueError('Expected record array')
            records[kind] = values
        return EvidenceBundle(**records, manifest=manifest,
                              manifest_hash=hashlib.sha256(payload).hexdigest())
    except Exception:
        raise ValueError('Invalid evidence bundle') from None
