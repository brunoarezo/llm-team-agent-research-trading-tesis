import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (14, 21, "int"),
    "open_hour": (0, 9, "int"),
    "atr_n": (5, 40, "int"),
    "mult_rango": (0.5, 2.5, "float"),
    "hold_max": (6, 16, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, close_hour, open_hour, atr_n, mult_rango, hold_max):
    idx = df.index
    hour = idx.hour if hasattr(idx, "hour") else pd.Index(idx).hour

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rango_barra = df["high"] - df["low"]
    rango_seguro = rango_barra.replace(0, np.nan)
    pos_cierre_en_rango = (df["close"] - df["low"]) / rango_seguro
    pos_cierre_en_rango = pos_cierre_en_rango.fillna(0.5)

    es_hora_cierre = pd.Series(hour == close_hour, index=idx)
    es_hora_apertura = pd.Series(hour == open_hour, index=idx)

    rango_normal = tr < (mult_rango * atr)
    cierre_no_panico = pos_cierre_en_rango > 0.25

    out = pd.DataFrame(index=idx)
    out["true_range"] = tr
    out["atr"] = atr
    out["pos_cierre_en_rango"] = pos_cierre_en_rango
    out["es_hora_cierre"] = es_hora_cierre
    out["es_hora_apertura"] = es_hora_apertura
    out["rango_normal"] = rango_normal
    out["cierre_no_panico"] = cierre_no_panico
    return out


def generate_signals(df, close_hour, open_hour, atr_n, mult_rango, hold_max):
    ind = indicators(df, close_hour, open_hour, atr_n, mult_rango, hold_max)
    n = len(df)

    condicion_entrada = (
        ind["es_hora_cierre"]
        & ind["rango_normal"]
        & ind["cierre_no_panico"]
        & ind["atr"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = condicion_entrada.to_numpy()
    apertura_arr = ind["es_hora_apertura"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if apertura_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits