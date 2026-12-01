import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (50, 300, "int"),
    "n_atr": (5, 30, "int"),
    "p_contr": (10.0, 60.0, "float"),
    "atr_lookback": (100, 400, "int"),
    "hold_bars": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_trend, n_atr, p_contr, atr_lookback, hold_bars):
    close = df["close"]
    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    tr = _true_range(df)
    atr_short = tr.rolling(n_atr, min_periods=n_atr).mean()

    # percentil rolling causal (usa solo datos hasta la barra actual)
    atr_pct_threshold = atr_short.rolling(atr_lookback, min_periods=atr_lookback).apply(
        lambda x: np.percentile(x, p_contr), raw=True
    )

    regime_up = (close > sma_trend).astype(float)
    range_contracted = (atr_short < atr_pct_threshold).astype(float)
    bullish_bar = (close > df["open"]).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr_short": atr_short,
            "atr_pct_threshold": atr_pct_threshold,
            "regime_up": regime_up,
            "range_contracted": range_contracted,
            "bullish_bar": bullish_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_trend, n_atr, p_contr, atr_lookback, hold_bars):
    ind = indicators(df, n_trend, n_atr, p_contr, atr_lookback, hold_bars)

    close = df["close"]
    sma_trend = ind["sma_trend"]

    regime_ok = close > sma_trend
    contraction_ok = ind["atr_short"] < ind["atr_pct_threshold"]
    bullish_bar = close > df["open"]

    entries = (regime_ok & contraction_ok & bullish_bar).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    regime_break = (~regime_ok).fillna(True).to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        if target < n:
            exits.iloc[target] = True
        # salida anticipada si el régimen se rompe en alguna barra posterior a la entrada
        end = min(target, n - 1)
        if i + 1 <= end:
            window = regime_break[i + 1 : end + 1]
            broken = np.flatnonzero(window)
            if broken.size > 0:
                exits.iloc[i + 1 + broken[0]] = True

    return entries, exits