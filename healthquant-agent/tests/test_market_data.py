"""Deterministic regression checks for market feature arithmetic."""
import numpy as np
import pandas as pd
import pytest

from data.ingestion.market_data import compute_rsi


@pytest.mark.parametrize("step, expected", [(0, 50), (1, 100), (-1, 0)])
def test_simple_mean_rsi_constant_direction(step, expected):
    """Flat prices are neutral; one-direction moves reach the RSI bounds."""
    prices = pd.Series(100.0 + step * np.arange(30))
    result = compute_rsi(prices)
    assert result.iloc[:14].isna().all()
    assert (result.iloc[14:] == expected).all()
    assert result.index.equals(prices.index)


def test_rsi_short_history_remains_unavailable():
    """Neutral RSI must not be invented before fourteen observed changes."""
    assert compute_rsi(pd.Series([100.0] * 14)).isna().all()


@pytest.mark.parametrize('failure', ['http', 'missing_symbol', 'malformed'])
def test_put_call_failure_is_unavailable_not_neutral(monkeypatch, caplog, failure):
    """Source failures must not create a neutral HMM input or leak error text."""
    from data.ingestion import market_data
    import requests

    class Response:
        text = 'metadata\nmetadata\nmetadata\nSymbol,Exchange,Calls,Puts,Total,Ratio\nSPY,C,100,150,250,1.5\n'

        def raise_for_status(self):
            if failure == 'http':
                raise requests.RequestException('private-error-marker')

    if failure == 'malformed':
        Response.text = 'invalid'
    monkeypatch.setattr(market_data.requests, 'get', lambda *args, **kwargs: Response())
    with pytest.raises(ValueError, match='XLV put/call data unavailable') as error:
        market_data.get_xlv_put_call_ratio('2024-01-02')
    assert 'private-error-marker' not in str(error.value)
    assert 'private-error-marker' not in caplog.text
