import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_lookback": (50, 400, "int"),
    "pct_bajo": (0.05, 0.50, "float"),
    "n_rango": (5, 40, "int"),
    "n_tendencia": (20, 200, "int"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def _pctile_rank(atr, n_lookback):
    def rank_last(x):
        last = x[-1]
        return np.mean(x <= last)

    return atr.rolling(n_lookback, min_periods=n_lookback).apply(rank_last, raw=True)


def indicators(df, n_atr, n_lookback, pct_bajo, n_rango, n_tendencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, n_atr)
    atr_pctile = _pctile_rank(atr, n_lookback)

    donchian_high = high.shift(1).rolling(n_rango, min_periods=n_rango).max()
    donchian_low = low.shift(1).rolling(n_rango, min_periods=n_rango).min()

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctile"] = atr_pctile
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["sma_tendencia"] = sma_tendencia
    out["compresion"] = (atr_pctile < pct_bajo).astype(float)
    out["ruptura_alcista"] = (close > donchian_high).astype(float)
    out["tendencia_alcista"] = (close > sma_tendencia).astype(float)
    return out


def generate_signals(df, n_atr, n_lookback, pct_bajo, n_rango, n_tendencia):
    close = df["close"].values
    n = len(df)

    ind = indicators(df, n_atr, n_lookback, pct_bajo, n_rango, n_tendencia)
    atr = ind["atr"].values
    atr_pctile = ind["atr_pctile"].values
    donchian_high = ind["donchian_high"].values
    donchian_low = ind["donchian_low"].values
    sma_tendencia = ind["sma_tendencia"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars = 24
    k_atr = 2.0

    in_position = False
    entry_idx = -1
    stop_price = np.nan

    for i in range(n):
        if (
            np.isnan(atr[i])
            or np.isnan(atr_pctile[i])
            or np.isnan(donchian_high[i])
            or np.isnan(donchian_low[i])
            or np.isnan(sma_tendencia[i])
        ):
            continue

        if not in_position:
            compresion = atr_pctile[i] < pct_bajo
            ruptura = close[i] > donchian_high[i]
            tendencia_ok = close[i] > sma_tendencia[i]
            if compresion and ruptura and tendencia_ok:
                entries[i] = True
                in_position = True
                entry_idx = i
                stop_price = close[i] - k_atr * atr[i]
        else:
            bars_in_trade = i - entry_idx
            hit_stop = close[i] < stop_price
            hit_breakdown = close[i] < donchian_low[i]
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_breakdown or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s