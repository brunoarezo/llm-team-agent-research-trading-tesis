import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 22, "int"),
    "pct_vol": (30.0, 90.0, "float"),
    "hold_bars": (2, 15, "int"),
    "vol_lookback": (20, 200, "int"),
}


def indicators(df, dia_entrada, hora_entrada, pct_vol, hold_bars, vol_lookback):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # percentil móvil del volumen usando solo datos ya conocidos (barra actual incluida)
    vol_rank = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["vol_rank"] = vol_rank
    out["is_target_bar"] = (dow == dia_entrada) & (hour == hora_entrada)
    return out


def generate_signals(df, dia_entrada, hora_entrada, pct_vol, hold_bars, vol_lookback):
    ind = indicators(df, dia_entrada, hora_entrada, pct_vol, hold_bars, vol_lookback)

    is_target_bar = ind["is_target_bar"]
    vol_ok = ind["vol_rank"] >= pct_vol

    entries = (is_target_bar & vol_ok).fillna(False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits