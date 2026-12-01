import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (10, 60, "int"),
    "ventana_larga": (60, 300, "int"),
    "pct": (0.05, 0.30, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana_corta, ventana_larga, pct, hold_max):
    ventana_corta = int(ventana_corta)
    ventana_larga = int(ventana_larga)
    hold_max = int(hold_max)

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread en niveles (no estacionario, se usa solo como referencia diagnóstica)
    s = log_a - log_b

    # Cambio acumulado del spread en ventana_corta barras: r = s - s.shift(ventana_corta)
    r = s - s.shift(ventana_corta)

    # Percentiles móviles de r sobre ventana_larga barras, calculados solo con datos pasados
    min_periods = max(ventana_corta + 5, ventana_larga // 3)
    umbral_bajo = r.rolling(window=ventana_larga, min_periods=min_periods).quantile(pct)
    umbral_alto = r.rolling(window=ventana_larga, min_periods=min_periods).quantile(1.0 - pct)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["r"] = r
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["barato"] = r < umbral_bajo
    out["caro"] = r > umbral_alto

    return out


def generate_signals(df_a, df_b, ventana_corta, ventana_larga, pct, hold_max):
    ventana_corta = int(ventana_corta)
    ventana_larga = int(ventana_larga)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, ventana_corta, ventana_larga, pct, hold_max)
    r = ind["r"]
    barato = ind["barato"].fillna(False)
    caro = ind["caro"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    r_vals = r.values
    barato_vals = barato.values
    caro_vals = caro.values

    # Estado: 0 = plano, 1 = largo el spread, -1 = corto el spread
    estado = 0
    barras_en_pos = 0
    r_prev = np.nan

    for i in range(n):
        r_i = r_vals[i]
        r_valid = not np.isnan(r_i)
        cruzo_cero = False
        if r_valid and not np.isnan(r_prev):
            # cruce de cero: cambio de signo (o toque exacto) respecto a la barra anterior
            if (r_prev < 0 and r_i >= 0) or (r_prev > 0 and r_i <= 0):
                cruzo_cero = True

        if estado == 1:
            barras_en_pos += 1
            if cruzo_cero or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if cruzo_cero or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

        if estado == 0 and r_valid:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0

        if r_valid:
            r_prev = r_i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto