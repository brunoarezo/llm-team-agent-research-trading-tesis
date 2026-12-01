import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "percentil_min_disp": (5.0, 50.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, percentil_min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    # Ventana de referencia para el percentil de dispersión: usamos una
    # ventana ampliada (n_ref = 5x ventana) calculada solo con datos pasados
    # mediante rolling causal (rank dentro de la ventana, sin mirar al futuro).
    n_ref = max(ventana * 5, ventana + 1)
    rango_percentil = desv.rolling(window=n_ref, min_periods=ventana).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["percentil_desv"] = rango_percentil
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, percentil_min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, percentil_min_disp, hold_max)
    z = ind["z"]
    percentil_desv = ind["percentil_desv"]

    valido = z.notna() & percentil_desv.notna()
    dispersion_suficiente = percentil_desv >= percentil_min_disp

    cond_barato = valido & dispersion_suficiente & (z < -umbral_z)
    cond_caro = valido & dispersion_suficiente & (z > umbral_z)
    cond_vuelta = valido & (z.abs() <= umbral_salida_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    idx = z.index
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    cond_barato_v = cond_barato.values
    cond_caro_v = cond_caro.values
    cond_vuelta_v = cond_vuelta.values

    for i in range(n):
        if posicion == 0:
            if cond_barato_v[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_v[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if cond_vuelta_v[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_vuelta_v[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto