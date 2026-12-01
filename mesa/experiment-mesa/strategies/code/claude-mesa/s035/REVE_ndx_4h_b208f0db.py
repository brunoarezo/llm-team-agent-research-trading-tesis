import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d_thr": (0.3, 2.5, "float"),
    "vol_cap": (0.10, 0.30, "float"),
    "hold_max": (6, 30, "int"),
}

BARS_PER_YEAR = 1542
HI_LOOKBACK = 20
ATR_N = 14
RV_LOOKBACK = 120
RV_LAG = 6


def _atr(high, low, close, n):
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, d_thr, vol_cap, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # hi20: max of CLOSES of the 20 bars strictly before current (closed) bar
    hi20 = close.shift(1).rolling(HI_LOOKBACK, min_periods=HI_LOOKBACK).max()

    atr14 = _atr(high, low, close, ATR_N)

    d = (hi20 - close) / atr14

    # realized vol anualizada sobre 120 barras cerradas que terminan 6 barras antes
    log_ret = np.log(close / close.shift(1))
    rv_raw = log_ret.rolling(RV_LOOKBACK, min_periods=RV_LOOKBACK).std()
    rv = rv_raw.shift(RV_LAG) * math.sqrt(BARS_PER_YEAR)

    out = pd.DataFrame(index=df.index)
    out["hi20"] = hi20
    out["atr14"] = atr14
    out["d"] = d
    out["rv"] = rv
    return out


def generate_signals(df, d_thr, vol_cap, hold_max):
    ind = indicators(df, d_thr, vol_cap, hold_max)
    close = df["close"]
    hi20 = ind["hi20"]
    d = ind["d"]
    rv = ind["rv"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (d >= d_thr) & (rv <= vol_cap)

    hold_max = int(hold_max)
    # asegurar múltiplo de 6 (si la grilla manda un valor no múltiplo, redondear al múltiplo de 6 más cercano, mínimo 6)
    hold_max = max(6, int(round(hold_max / 6.0)) * 6)

    in_position = False
    entry_idx = -1
    frozen_hi20 = np.nan

    cond_arr = entry_cond.values
    close_arr = close.values
    hi20_arr = hi20.values

    for i in range(n):
        if in_position:
            # evaluar salida (a): recuperación de nivel, al cierre
            recovered = close_arr[i] >= frozen_hi20 if not np.isnan(frozen_hi20) else False
            bars_held = i - entry_idx
            timeout = bars_held >= hold_max

            if recovered or timeout:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                frozen_hi20 = np.nan
            continue

        # no en posicion: evaluar entrada
        if cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            frozen_hi20 = hi20_arr[i]

    return entries, exits