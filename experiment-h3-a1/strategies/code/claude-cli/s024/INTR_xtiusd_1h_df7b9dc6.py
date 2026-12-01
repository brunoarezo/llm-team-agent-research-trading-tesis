import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (13, 20, "int"),
    "hora_salida": (7, 14, "int"),
    "umbral_ret": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (6, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, hora_salida, umbral_ret, n_atr, hold_bars):
    idx = df.index
    hours = idx.hour

    # ATR aproximado por barras horarias (usa solo barras cerradas anteriores)
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    # Día calendario para acumular el retorno intradía
    day_id = pd.Series(idx.date, index=idx)

    # Primer close de cada jornada (aproximación al open de sesión)
    first_close_of_day = df.groupby(day_id)["close"].transform("first")

    ret_intradia = (df["close"] - first_close_of_day) / first_close_of_day

    # Umbral en unidades de retorno: ATR relativo al precio, escalado
    atr_rel = atr / df["close"].shift(1)
    umbral_series = umbral_ret * atr_rel

    is_entry_hour = pd.Series(hours == hora_entrada, index=idx)
    is_exit_hour = pd.Series(hours == hora_salida, index=idx)

    out = pd.DataFrame(index=idx)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["ret_intradia"] = ret_intradia
    out["umbral_series"] = umbral_series
    out["is_entry_hour"] = is_entry_hour
    out["is_exit_hour"] = is_exit_hour
    out["day_id_code"] = pd.factorize(day_id)[0]

    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret, n_atr, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entry_raw = (
        ind["is_entry_hour"]
        & (ind["ret_intradia"] < -ind["umbral_series"])
        & ind["atr"].notna()
        & ind["ret_intradia"].notna()
    )

    entry_idx_positions = np.flatnonzero(cond_entry_raw.to_numpy())

    in_position = False
    bars_since_entry = 0
    entry_pos = -1

    entry_hour_flags = ind["is_entry_hour"].to_numpy()
    exit_hour_flags = ind["is_exit_hour"].to_numpy()
    cond_entry_arr = cond_entry_raw.to_numpy()

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # salida por hora_salida en sesion siguiente O por hold_bars, lo que ocurra antes
            if exit_hour_flags[i] and i > entry_pos:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                entry_pos = -1
            elif bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                entry_pos = -1
        else:
            if cond_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
                entry_pos = i

    # Si queda una posición abierta al final, no forzamos salida artificial
    # (la capa de portfolio maneja el cierre final si aplica).

    return entries, exits