import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (5, 8, "int"),
    "hora_fin": (11, 14, "int"),
    "vol_pct": (0.70, 0.95, "float"),
    "pos_cierre": (0.20, 0.45, "float"),
    "sma_n": (100, 250, "int"),
}

def _hour_series(df):
    return pd.Series(df.index.hour, index=df.index)

def indicators(df, hora_ini, hora_fin, vol_pct, pos_cierre, sma_n):
    eps = 1e-9
    hour = _hour_series(df)

    in_window = (hour >= hora_ini) & (hour <= hora_fin)

    vol_rank = pd.Series(np.nan, index=df.index)
    for h in range(24):
        mask = hour == h
        if mask.sum() == 0:
            continue
        s = df.loc[mask, "volume"]
        rank = s.rolling(200, min_periods=5).apply(
            lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan,
            raw=True,
        )
        vol_rank.loc[mask] = rank

    close_pos = (df["close"] - df["low"]) / (df["high"] - df["low"] + eps)
    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame({
        "hour": hour,
        "in_window": in_window.astype(float),
        "vol_rank": vol_rank,
        "close_pos": close_pos,
        "sma": sma,
        "above_sma": (df["close"] > sma).astype(float),
    }, index=df.index)
    return out

def generate_signals(df, hora_ini, hora_fin, vol_pct, pos_cierre, sma_n):
    eps = 1e-9
    ind = indicators(df, hora_ini, hora_fin, vol_pct, pos_cierre, sma_n)

    cond_window = ind["in_window"] > 0.5
    cond_vol = ind["vol_rank"] > vol_pct
    cond_close = ind["close_pos"] < pos_cierre
    cond_regime = ind["above_sma"] > 0.5

    entries = (cond_window & cond_vol & cond_close & cond_regime).fillna(False)

    hour = ind["hour"]
    hora_salida = hora_fin + 3  # apertura del efectivo de EE.UU., tras la ventana de entrada
    hold_max = 8

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.where(entries.values)[0]
    idx_arr = df.index

    for i in entry_idx:
        entry_high = df["high"].iloc[i]
        j_exit = None
        for j in range(i + 1, min(i + 1 + hold_max, n)):
            h = hour.iloc[j]
            if df["close"].iloc[j] > entry_high:
                j_exit = j
                break
            if h > hora_salida:
                j_exit = j
                break
        if j_exit is None:
            j_exit = min(i + hold_max, n - 1)
        exits.iloc[j_exit] = True

    return entries, exits