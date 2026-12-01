import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (0.5, 1.5, "float"),
    "hora_cierre": (18, 23, "int"),
    "hora_apertura": (12, 17, "int"),
    "hold_max": (10, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, rango_mult, hora_cierre, hora_apertura, hold_max):
    tr = _true_range(df)
    atr_corto = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_largo = tr.rolling(window=100, min_periods=100).mean()

    ratio = atr_corto / atr_largo

    hora = df.index.hour
    es_cierre = pd.Series(hora == hora_cierre, index=df.index)
    es_apertura = pd.Series(hora == hora_apertura, index=df.index)

    dia_tranquilo = ratio < rango_mult

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_rango"] = ratio
    out["es_cierre_contado"] = es_cierre
    out["es_apertura_contado"] = es_apertura
    out["dia_tranquilo"] = dia_tranquilo
    return out


def generate_signals(df, atr_n, rango_mult, hora_cierre, hora_apertura, hold_max):
    ind = indicators(df, atr_n, rango_mult, hora_cierre, hora_apertura, hold_max)

    entries = (ind["es_cierre_contado"] & ind["dia_tranquilo"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    es_apertura_arr = ind["es_apertura_contado"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if es_apertura_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits