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
