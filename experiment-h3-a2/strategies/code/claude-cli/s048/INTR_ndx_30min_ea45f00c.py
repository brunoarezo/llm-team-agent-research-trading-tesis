import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 15, "int"),
    "ret_umbral": (0.003, 0.02, "float"),
    "tercio_umbral": (0.2, 0.45, "float"),
    "hold_bars": (2, 8, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}

_ATR_N = 14


def _session_open(df):
    dates = df.index.normalize()
    grp = pd.Series(dates, index=df.index)
    first_open = df["open"].groupby(grp).transform("first")
    return first_open


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, hora_entrada, ret_umbral, tercio_umbral, hold_bars, tp_atr):
    session_open = _session_open(df)
    ret_sesion = df["close"] / session_open - 1.0

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_en_rango = (df["close"] - df["low"]) / rango

    atr = _atr(df, _ATR_N)

    es_hora_entrada = df.index.hour == hora_entrada

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["ret_sesion"] = ret_sesion
    out["posicion_en_rango"] = posicion_en_rango
    out["atr"] = atr
    out["es_hora_entrada"] = es_hora_entrada.astype(int)
    return out


def generate_signals(df, hora_entrada, ret_umbral, tercio_umbral, hold_bars, tp_atr):
    ind = indicators(df, hora_entrada, ret_umbral, tercio_umbral, hold_bars, tp_atr)

    cond_hora = ind["es_hora_entrada"].astype(bool)
    cond_retroceso = ind["ret_sesion"] < -ret_umbral
    cond_tercio_inf = ind["posicion_en_rango"] < tercio_umbral

    entries = (cond_hora & cond_retroceso & cond_tercio_inf).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    atr_arr = ind["atr"].to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            tp_reached = (
                not math.isnan(entry_atr)
                and entry_atr > 0
                and high_arr[i] >= entry_price + tp_atr * entry_atr
            )
            if bars_held >= hold_bars or tp_reached:
                exits_arr[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    if in_pos and n > 0:
        exits_arr[-1] = True

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits