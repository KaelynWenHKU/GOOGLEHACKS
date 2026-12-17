"""Synthetic contract tests; these are not provider data or backtest evidence."""
import pandas as pd
import pytest
from data.ingestion import market_data


def rows(**changes):
    record = dict(date='2024-01-02', symbol='XLV', calls=100, puts=150)
    record.update(changes)
    return pd.DataFrame([record])


def test_volume_ratio_uses_names_not_column_positions():
    frame = rows()[['puts', 'date', 'calls', 'symbol']]
    assert market_data.parse_xlv_put_call(frame, '2024-01-02') == 1.5
    assert market_data.parse_xlv_put_call(rows(puts=0), '2024-01-02') == 0


@pytest.mark.parametrize('changes', [
    dict(date='2024-01-03'), dict(symbol='SPY'), dict(calls=0),
    dict(calls=-1), dict(puts=-1), dict(calls=float('inf')),
    dict(puts=float('nan')), dict(calls=True), dict(puts=1.5),
    dict(calls='private-error-marker'),
])
def test_invalid_observation_is_unavailable(changes):
    with pytest.raises(ValueError, match='XLV put/call data unavailable'):
        market_data.parse_xlv_put_call(rows(**changes), '2024-01-02')


def test_duplicate_and_missing_schema_rejected():
    for frame in [pd.concat([rows(), rows()]), rows().drop(columns='calls'),
                  pd.DataFrame(), pd.concat([rows(), rows()['calls']], axis=1)]:
        with pytest.raises(ValueError, match='XLV put/call data unavailable'):
            market_data.parse_xlv_put_call(frame, '2024-01-02')


def test_unverified_remote_source_cannot_supply_feature(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('Unverified provider adapter must not request data')
    monkeypatch.setattr(market_data.requests, 'get', unexpected)
    with pytest.raises(ValueError, match='XLV put/call data unavailable'):
        market_data.get_xlv_put_call_ratio('2024-01-02')
