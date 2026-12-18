"""Local integrity tests use synthetic evidence, never production observations."""
import hashlib
import json
import pytest
from data.evidence import load_bundle


@pytest.fixture
def bundle(tmp_path):
    files = {}
    for kind in ('prices', 'options', 'trial_revisions', 'pdufa_revisions', 'universe_history'):
        payload = b'[]'
        (tmp_path / f'{kind}.json').write_bytes(payload)
        files[kind] = {'path': f'{kind}.json', 'sha256': hashlib.sha256(payload).hexdigest()}
    manifest = {'schema_version': 1, 'files': files}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    return tmp_path, manifest


def save(path, manifest):
    (path / 'manifest.json').write_text(json.dumps(manifest))


def test_load_preserves_identity_but_does_not_certify_training(bundle):
    path, manifest = bundle
    loaded = load_bundle(path)
    assert loaded.prices == []
    assert loaded.options == []
    assert loaded.manifest == manifest
    assert loaded.manifest_hash == hashlib.sha256((path / 'manifest.json').read_bytes()).hexdigest()
    assert not hasattr(loaded, 'ready')


@pytest.mark.parametrize('failure', ['tampered', 'missing', 'traversal', 'absolute', 'symlink', 'schema', 'duplicate', 'not_list'])
def test_invalid_bundle_rejected_without_payload_leak(bundle, failure, tmp_path):
    path, manifest = bundle
    if failure == 'tampered':
        (path / 'prices.json').write_text('["private-marker"]')
    elif failure == 'missing':
        (path / 'prices.json').unlink()
    elif failure in ('traversal', 'absolute', 'symlink'):
        outside = path.parent / (path.name + '-outside.json')
        outside.write_bytes(b'[]')
        if failure == 'symlink':
            (path / 'link.json').symlink_to(outside)
            name = 'link.json'
        else:
            name = str(outside) if failure == 'absolute' else '../' + outside.name
        manifest['files']['prices']['path'] = name
        save(path, manifest)
    elif failure == 'schema':
        manifest['schema_version'] = 2
        save(path, manifest)
    elif failure == 'duplicate':
        (path / 'manifest.json').write_text('{"schema_version":1,"schema_version":2}')
    else:
        payload = b'{"private-marker": 1}'
        (path / 'prices.json').write_bytes(payload)
        manifest['files']['prices']['sha256'] = hashlib.sha256(payload).hexdigest()
        save(path, manifest)
    with pytest.raises(ValueError, match='Invalid evidence bundle') as error:
        load_bundle(path)
    assert 'private-marker' not in str(error.value)


def test_nonempty_records_round_trip(bundle):
    path, manifest = bundle
    records = [{'date': '2024-01-02', 'symbol': 'XLV', 'close': 100.0}]
    payload = json.dumps(records).encode()
    (path / 'prices.json').write_bytes(payload)
    manifest['files']['prices']['sha256'] = hashlib.sha256(payload).hexdigest()
    save(path, manifest)
    assert load_bundle(path).prices == records


@pytest.mark.parametrize('payload', [b'[NaN]', b'[1]', b'[{"x":1,"x":2}]'])
def test_invalid_record_json_rejected_even_with_valid_hash(bundle, payload):
    path, manifest = bundle
    (path / 'prices.json').write_bytes(payload)
    manifest['files']['prices']['sha256'] = hashlib.sha256(payload).hexdigest()
    save(path, manifest)
    with pytest.raises(ValueError, match='Invalid evidence bundle'):
        load_bundle(path)
