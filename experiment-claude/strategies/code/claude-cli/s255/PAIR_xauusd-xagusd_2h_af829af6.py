import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "pctl_bajo": (5.0, 20.0, "float"),
    "pctl_alto": (80.0, 95.0, "float"),
    "vol_max": (1.5, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, pctl_bajo, pctl_alto, vol_max, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b

    mediana_movil = ratio.rolling(ventana, min_periods=ventana).median()
    umbral_bajo = ratio.rolling(ventana, min_periods=ventana).quantile(pctl_bajo / 100.0)
    umbral_alto = ratio.rolling(ventana, min_periods=ventana).quantile(pctl_alto / 100.0)

    diffs = ratio.diff()
    vol_actual = diffs.rolling(ventana, min_periods=ventana).std()
    vol_mediana_larga = vol_actual.expanding(min_periods=ventana).median()
    regimen_ok = vol_actual <= (vol_max * vol_mediana_larga)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["mediana_movil"] = mediana_movil
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["vol_actual"] = vol_actual
    out["vol_mediana_larga"] = vol_mediana_larga
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, ventana, pctl_bajo, pctl_alto, vol_max, hold_max):
    ind = indicators(df_a, df_b, ventana, pctl_bajo, pctl_alto, vol_max, hold_max)

    ratio = ind["ratio"]
    mediana_movil = ind["mediana_movil"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_alto = ind["umbral_alto"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    valido = ratio.notna() & mediana_movil.notna() & umbral_bajo.notna() & umbral_alto.notna()

    barato = valido & regimen_ok & (ratio < umbral_bajo)
    caro = valido & regimen_ok & (ratio > umbral_alto)

    n = len(ratio)
    entradas_largo = pd.Series(False, index=ratio.index)
    salidas_largo = pd.Series(False, index=ratio.index)
    entradas_corto = pd.Series(False, index=ratio.index)
    salidas_corto = pd.Series(False, index=ratio.index)

    ratio_vals = ratio.values
    mediana_vals = mediana_movil.values
    barato_vals = barato.values
    caro_vals = caro.values
    valido_vals = valido.values

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            cruce_mediana = ratio_vals[i] >= mediana_vals[i]
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_mediana or tiempo_agotado:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_mediana = ratio_vals[i] <= mediana_vals[i]
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_mediana or tiempo_agotado:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo[:] = el
    salidas_largo[:] = sl
    entradas_corto[:] = ec
    salidas_corto[:] = sc

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto