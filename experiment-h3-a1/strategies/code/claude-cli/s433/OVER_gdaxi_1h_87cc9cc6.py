import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_hour": (15, 22, "int"),
    "hold_bars": (1, 14, "int"),
    "vol_lookback": (20, 250, "int"),
    "vol_max_pct": (0.5, 1.0, "float"),
}


def indicators(df, close_hour, hold_bars, vol_lookback, vol_max_pct):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # volatilidad realizada: desviacion tipica de retornos log de las ultimas
    # vol_lookback barras, usando solo informacion ya cerrada
    realized_vol = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # percentil de la vol actual dentro de su propia distribucion de los
    # ultimos 500 valores (rolling, sin mirar al futuro)
    def _rolling_rank(s, window):
        def rank_last(x):
            arr = x.to_numpy()
            last = arr[-1]
            if np.isnan(last):
                return np.nan
            valid = arr[~np.isnan(arr)]
            if valid.size == 0:
                return np.nan
            return (valid <= last).sum() / valid.size

        return s.rolling(window=window, min_periods=max(2, window // 5)).apply(
            rank_last, raw=False
        )

    vol_rank = _rolling_rank(realized_vol, 500)

    is_close_hour = (df.index.hour == close_hour).astype(int)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "realized_vol": realized_vol,
            "vol_rank": vol_rank,
            "is_close_hour": is_close_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_hour, hold_bars, vol_lookback, vol_max_pct):
    ind = indicators(df, close_hour, hold_bars, vol_lookback, vol_max_pct)

    is_close_hour = ind["is_close_hour"] == 1
    vol_ok = ind["vol_rank"] <= vol_max_pct

    entries = (is_close_hour & vol_ok).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits_arr = np.zeros(n, dtype=bool)

    exit_idx = entry_idx + hold_bars
    valid = exit_idx < n
    exits_arr[exit_idx[valid]] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits