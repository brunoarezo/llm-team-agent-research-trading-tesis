import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "panic_n": (2, 12, "int"),
    "panic_mult": (0.5, 4.0, "float"),
    "vol_pct": (0.3, 0.9, "float"),
    "hold_bars": (1, 4, "int"),
}

_ATR_N = 14
_VOL_N = 24
_VOL_LOOKBACK = 500


def indicators(df, entry_hour, panic_n, panic_mult, vol_pct, hold_bars):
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
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()
    atr_lag = atr.shift(1)

    # retorno acumulado de las ultimas panic_n barras cerradas ANTERIORES
    # a la barra de entrada (bar i usa datos hasta i-1)
    panic_ret = close.shift(1) / close.shift(1 + panic_n) - 1.0

    # umbral de pánico expresado como retorno, en unidades de ATR sobre
    # el precio previo a la barra de entrada
    panic_threshold = -panic_mult * atr_lag / close.shift(1)

    ret1 = close.pct_change()
    realized_vol = ret1.rolling(_VOL_N, min_periods=_VOL_N).std()
    realized_vol_lag = realized_vol.shift(1)

    vol_rank = realized_vol_lag.rolling(_VOL_LOOKBACK, min_periods=_ATR_N).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr_lag"] = atr_lag
    out["panic_ret"] = panic_ret
    out["panic_threshold"] = panic_threshold
    out["realized_vol_lag"] = realized_vol_lag
    out["vol_rank"] = vol_rank
    out["hour"] = hour
    return out


def generate_signals(df, entry_hour, panic_n, panic_mult, vol_pct, hold_bars):
    ind = indicators(df, entry_hour, panic_n, panic_mult, vol_pct, hold_bars)

    hour_match = ind["hour"] == entry_hour
    panic_ok = ind["panic_ret"] > ind["panic_threshold"]
    vol_ok = ind["vol_rank"] < vol_pct

    valid = (
        ind["panic_threshold"].notna()
        & ind["panic_ret"].notna()
        & ind["vol_rank"].notna()
    )

    entries = (hour_match & panic_ok & vol_ok & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits.iloc[j] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits