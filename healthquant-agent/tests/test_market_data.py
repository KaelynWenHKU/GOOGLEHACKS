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


def relative_prices():
    """Synthetic prices for arithmetic tests only, never training evidence."""
    return pd.DataFrame({'IBB': 100 * np.exp(.02 * np.arange(30)),
                         'SPY': 100 * np.exp(.005 * np.arange(30))},
                        index=pd.bdate_range('2024-01-02', periods=30))


def test_relative_return_uses_matching_twenty_sessions():
    from data.ingestion.market_data import compute_ibb_spy_ratio
    assert compute_ibb_spy_ratio(relative_prices()) == pytest.approx(.3)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1, 0])
@pytest.mark.parametrize('position', [-1, -10])
def test_relative_return_rejects_invalid_observations(bad, position):
    from data.ingestion.market_data import compute_ibb_spy_ratio
    prices = relative_prices()
    prices.iloc[position, 0] = bad
    with pytest.raises(ValueError):
        compute_ibb_spy_ratio(prices)


@pytest.mark.parametrize('problem', ['duplicate', 'unsorted', 'missing_date'])
def test_relative_return_rejects_invalid_dates(problem):
    from data.ingestion.market_data import compute_ibb_spy_ratio
    prices = relative_prices()
    dates = list(prices.index)
    if problem == 'duplicate':
        dates[-1] = dates[-2]
    elif problem == 'unsorted':
        dates[-1], dates[-2] = dates[-2], dates[-1]
    else:
        dates[-1] = pd.NaT
    prices.index = pd.DatetimeIndex(dates)
    with pytest.raises(ValueError):
        compute_ibb_spy_ratio(prices)


@pytest.mark.parametrize('function', ['compute_xlv_ret_5d', 'compute_xlv_vol_20d'])
@pytest.mark.parametrize('bad', [np.nan, np.inf, 0, -1])
@pytest.mark.parametrize('position', [-1, -3])
def test_xlv_rejects_bad_prices(function, bad, position):
    from data.ingestion import market_data
    prices = pd.DataFrame({'XLV': 100 * np.exp(.01 * np.arange(30))},
                          index=pd.bdate_range('2024-01-02', periods=30))
    prices.iloc[position, 0] = bad
    with pytest.raises(ValueError):
        getattr(market_data, function)(prices)


@pytest.mark.parametrize('function', ['compute_xlv_ret_5d', 'compute_xlv_vol_20d'])
@pytest.mark.parametrize('problem', ['duplicate', 'unsorted', 'missing_date'])
def test_xlv_rejects_invalid_dates(function, problem):
    from data.ingestion import market_data
    prices = relative_prices().rename(columns={'IBB': 'XLV'})
    dates = list(prices.index)
    if problem == 'duplicate':
        dates[-1] = dates[-2]
    elif problem == 'unsorted':
        dates[-1], dates[-2] = dates[-2], dates[-1]
    else:
        dates[-1] = pd.NaT
    prices.index = pd.DatetimeIndex(dates)
    with pytest.raises(ValueError):
        getattr(market_data, function)(prices)


def test_xlv_constant_log_growth():
    from data.ingestion.market_data import compute_xlv_ret_5d, compute_xlv_vol_20d
    prices = pd.DataFrame({'XLV': 100 * np.exp(.01 * np.arange(30))},
                          index=pd.bdate_range('2024-01-02', periods=30))
    assert compute_xlv_ret_5d(prices) == pytest.approx(.05)
    assert compute_xlv_vol_20d(prices) == pytest.approx(0, abs=1e-14)
