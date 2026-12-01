import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "dia_inicio": (1, 3, "int"),
    "dia_fin": (2, 4, "int"),
    "ultimas_n": (2, 12, "int"),
    "q": (1.0, 2.5, "float"),
}


def _rango_dias(dia_inicio, dia_fin):
    # dia_inicio/dia_fin en escala 0=lunes ... 4=viernes
    lo = min(dia_inicio, dia_fin)
    hi = max(dia_inicio, dia_fin)
    return set(range(lo, hi + 1))


def indicators(df, hora_entrada, dia_inicio, dia_fin, ultimas_n, q):
    vol = df["volume"]

    vol_corto = vol.rolling(window=ultimas_n, min_periods=ultimas_n).mean()
    vol_largo = vol.rolling(window=20 * ultimas_n, min_periods=20 * ultimas_n).mean()

    # Usamos solo información de barras ya cerradas antes de la actual:
    # desplazamos una posición para no incluir la barra en curso.
    vol_corto_prev = vol_corto.shift(1)
    vol_largo_prev = vol_largo.shift(1)

    ratio_actividad = vol_corto_prev / vol_largo_prev

    hora = df.index.hour
    dow = df.index.dayofweek
    dias_activos = _rango_dias(dia_inicio, dia_fin)

    hora_ok = pd.Series(hora == hora_entrada, index=df.index)
    dia_ok = pd.Series(np.isin(dow, list(dias_activos)), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["vol_corto_prev"] = vol_corto_prev
    out["vol_largo_prev"] = vol_largo_prev
    out["ratio_actividad"] = ratio_actividad
    out["hora_ok"] = hora_ok.astype(float)
    out["dia_ok"] = dia_ok.astype(float)
    return out


def generate_signals(df, hora_entrada, dia_inicio, dia_fin, ultimas_n, q):
    ind = indicators(df, hora_entrada, dia_inicio, dia_fin, ultimas_n, q)

    condicion_actividad = ind["ratio_actividad"] > q
    condicion_hora = ind["hora_ok"] > 0.5
    condicion_dia = ind["dia_ok"] > 0.5

    entries = (condicion_hora & condicion_dia & condicion_actividad).fillna(False)

    hold_bars = 4
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits