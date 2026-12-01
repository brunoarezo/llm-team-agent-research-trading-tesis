import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_debilidad": (3, 15, "int"),
    "n_tendencia": (20, 150, "int"),
    "hold_bars": (3, 30, "int"),
    "dias_entrada_code": (0, 2, "int"),
}


def _dias_set(dias_entrada_code):
    # 0 -> lunes y martes, 1 -> solo lunes, 2 -> lunes, martes y miercoles
    if dias_entrada_code == 0:
        return {0, 1}
    elif dias_entrada_code == 1:
        return {0}
    else:
        return {0, 1, 2}


def indicators(df, n_debilidad, n_tendencia, hold_bars, dias_entrada_code):
    close = df["close"]

    close_prev_debilidad = close.shift(n_debilidad)
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    max_prev_debilidad = close.shift(1).rolling(window=n_debilidad, min_periods=n_debilidad).max()
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["close_prev_debilidad"] = close_prev_debilidad
    out["sma_tendencia"] = sma_tendencia
    out["max_prev_debilidad"] = max_prev_debilidad
    out["dia_semana"] = dia_semana
    return out


def generate_signals(df, n_debilidad, n_tendencia, hold_bars, dias_entrada_code):
    ind = indicators(df, n_debilidad, n_tendencia, hold_bars, dias_entrada_code)

    dias_validos = _dias_set(dias_entrada_code)
    dia_ok = ind["dia_semana"].isin(dias_validos)
    debil = ind["close"] < ind["close_prev_debilidad"]
    sobre_tendencia = ind["close"] > ind["sma_tendencia"]

    entries_raw = dia_ok & debil & sobre_tendencia
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    close_vals = ind["close"].values
    max_debil_vals = ind["max_prev_debilidad"].values
    entries_arr = entries_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            objetivo_alcanzado = (not np.isnan(target_level)) and (close_vals[i] > target_level)
            if bars_since_entry >= hold_bars or objetivo_alcanzado:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                continue

        if not in_position and entries_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            target_level = max_debil_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s