import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.35, 0.9, "float"),
    "mult_actividad": (0.8, 3.0, "float"),
    "ventana_actividad": (10, 60, "int"),
    "min_barras_dia": (1, 6, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, pos_cierre, mult_actividad, ventana_actividad, min_barras_dia, hold_bars):
    day = df.index.normalize()
    day_s = pd.Series(day, index=df.index)

    bar_pos = day_s.groupby(day_s.values).cumcount()

    low_shift = df["low"].shift(1)
    min_acum_dia = low_shift.groupby(day_s.values).cummin()

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    pos_en_rango = (df["close"] - df["low"]) / rng

    vol_shift = df["volume"].shift(1)
    vol_mediana = vol_shift.rolling(ventana_actividad, min_periods=ventana_actividad).median()

    barrido = df["low"] < min_acum_dia

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["min_acum_dia"] = min_acum_dia
    out["pos_en_rango"] = pos_en_rango
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = df["volume"] / vol_mediana
    out["barrido"] = barrido.astype(float)

    return out


def generate_signals(df, pos_cierre, mult_actividad, ventana_actividad, min_barras_dia, hold_bars):
    ind = indicators(df, pos_cierre, mult_actividad, ventana_actividad, min_barras_dia, hold_bars)

    day = df.index.normalize()
    day_s = pd.Series(day, index=df.index)
    es_ultima_barra_dia = day_s != day_s.shift(-1)

    cond_barrido = ind["barrido"] > 0
    cond_rechazo = ind["pos_en_rango"] > pos_cierre
    cond_actividad = ind["vol_ratio"] > mult_actividad
    cond_min_barras = ind["bar_pos"] >= min_barras_dia

    entries = (cond_barrido & cond_rechazo & cond_actividad & cond_min_barras).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    low_vals = df["low"].to_numpy()
    close_vals = df["close"].to_numpy()
    day_vals = day_s.to_numpy()
    ultima_vals = es_ultima_barra_dia.to_numpy()

    for i in entry_idx:
        low_entrada = low_vals[i]
        dia_entrada = day_vals[i]
        exit_i = None
        for j in range(i + 1, n):
            if day_vals[j] != dia_entrada:
                exit_i = j - 1
                break
            if close_vals[j] < low_entrada:
                exit_i = j
                break
            if (j - i) >= hold_bars:
                exit_i = j
                break
            if ultima_vals[j]:
                exit_i = j
                break
        if exit_i is None:
            exit_i = n - 1
        exits.iloc[exit_i] = True

    return entries, exits