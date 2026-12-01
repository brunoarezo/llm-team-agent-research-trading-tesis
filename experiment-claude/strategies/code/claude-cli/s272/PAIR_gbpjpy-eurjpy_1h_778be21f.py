import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ancla": (18, 23, "int"),
    "hora_entrada": (0, 4, "int"),
    "hora_salida": (8, 16, "int"),
    "vol_n": (5, 60, "int"),
    "push": (0.3, 3.0, "float"),
}


def _residuo(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    idx_comun = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx_comun)
    close_b = close_b.reindex(idx_comun)
    r = np.log(close_a) - np.log(close_b)
    r.name = "r"
    return r


def indicators(df_a, df_b, hora_ancla, hora_entrada, hora_salida, vol_n, push):
    r = _residuo(df_a, df_b)
    idx = r.index
    hour = pd.Series(idx.hour, index=idx)

    # Dispersión típica del residuo, causal (solo usa barras pasadas y la actual)
    diff_r = r.diff()
    vol = diff_r.rolling(int(vol_n), min_periods=int(vol_n)).std()

    # Ancla: último valor de r observado en la barra que cierra a `hora_ancla`,
    # propagado hacia adelante (ffill es causal: nunca usa el futuro)
    es_barra_ancla = (hour == int(hora_ancla))
    ancla = r.where(es_barra_ancla).ffill()

    d = r - ancla
    n = d / vol
    n = n.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["hour"] = hour
    out["ancla"] = ancla
    out["vol"] = vol
    out["d"] = d
    out["n"] = n

    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, hora_ancla, hora_entrada, hora_salida, vol_n, push):
    ind = indicators(df_a, df_b, hora_ancla, hora_entrada, hora_salida, vol_n, push)
    n = ind["n"]
    hour = ind["hour"]
    idx = ind.index

    hora_entrada_1 = int(hora_entrada)
    hora_entrada_2 = (hora_entrada_1 + 1) % 24
    hora_salida_i = int(hora_salida)

    ventana_entrada = (hour == hora_entrada_1) | (hour == hora_entrada_2)
    n_valido = n.notna()

    cond_largo = ventana_entrada & n_valido & (n < -push)
    cond_corto = ventana_entrada & n_valido & (n > push)
    cond_cualquiera = (cond_largo | cond_corto).fillna(False)

    # Máximo una entrada por día: solo la primera barra del día que cumple condición
    dia = pd.Series(idx.normalize(), index=idx)
    conteo_dia = cond_cualquiera.astype(int).groupby(dia).cumsum()
    primera_del_dia = cond_cualquiera & (conteo_dia == 1)

    entradas_largo = (primera_del_dia & cond_largo).fillna(False).astype(bool)
    entradas_corto = (primera_del_dia & cond_corto).fillna(False).astype(bool)

    # Salida por horizonte horario o por cruce de cero del residuo normalizado
    n_prev = n.shift(1)
    cruce_hacia_arriba = (n_prev < 0) & (n >= 0)
    cruce_hacia_abajo = (n_prev > 0) & (n <= 0)
    salida_horaria = (hour == hora_salida_i)

    salidas_largo = (salida_horaria | cruce_hacia_arriba).fillna(False).astype(bool)
    salidas_corto = (salida_horaria | cruce_hacia_abajo).fillna(False).astype(bool)

    # Exclusividad estricta entre entrada larga y entrada corta
    ambas_entradas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambas_entradas
    entradas_corto = entradas_corto & ~ambas_entradas

    # Exclusividad estricta entre salida larga y salida corta
    ambas_salidas = salidas_largo & salidas_corto
    salidas_largo = salidas_largo & ~ambas_salidas
    salidas_corto = salidas_corto & ~ambas_salidas

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False).astype(bool)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False).astype(bool)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False).astype(bool)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto