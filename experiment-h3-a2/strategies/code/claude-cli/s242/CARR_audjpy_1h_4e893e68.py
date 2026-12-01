import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_rollover": (0, 23, "int"),
    "vol_n": (10, 60, "int"),
    "lookback": (100, 800, "int"),
    "vol_pct": (20.0, 60.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, hora_rollover, vol_n, lookback, vol_pct, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_n).std()

    vol_rank = realized_vol.rolling(lookback).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]) * 100.0,
        raw=False,
    )

    hora = df.index.hour
    is_rollover_hour = pd.Series(hora == hora_rollover, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank
    out["is_rollover_hour"] = is_rollover_hour.astype(float)
    out["vol_pct_threshold"] = float(vol_pct)

    return out


def generate_signals(df, hora_rollover, vol_n, lookback, vol_pct, hold_bars):
    ind = indicators(df, hora_rollover, vol_n, lookback, vol_pct, hold_bars)

    calma = ind["vol_rank_pct"] < vol_pct
    en_hora = ind["is_rollover_hour"] > 0.5

    valid = ind["vol_rank_pct"].notna()

    entries = (en_hora & calma & valid).fillna(False)

    n = len(df)
    exit_flags = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())

    vol_expandida = (ind["vol_rank_pct"] >= vol_pct).fillna(False).to_numpy()

    for idx in entry_idx:
        limite = min(idx + hold_bars, n - 1)
        salida_temporal = limite

        salida_vol = None
        for j in range(idx + 1, limite + 1):
            if vol_expandida[j]:
                salida_vol = j
                break

        if salida_vol is not None:
            exit_flags[salida_vol] = True
        else:
            exit_flags[salida_temporal] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits