import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "ancla_barras": (1, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def _zscore_components(df_a, df_b, ventana, ancla_barras):
    idx = df_a.index
    close_sp = df_a["close"]
    close_dax = df_b["close"].reindex(idx)

    log_sp = np.log(close_sp)
    log_dax = np.log(close_dax)

    r_sp = log_sp - log_sp.shift(ancla_barras)
    r_dax = log_dax - log_dax.shift(ancla_barras)

    d = r_sp - r_dax
    media = d.rolling(ventana, min_periods=ventana).mean()
    desviacion = d.rolling(ventana, min_periods=ventana).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)

    z = (d - media) / desviacion_segura

    return r_sp, r_dax, d, media, desviacion, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ancla_barras, hold_max):
    r_sp, r_dax, d, media, desviacion, z = _zscore_components(
        df_a, df_b, ventana, ancla_barras
    )

    out = pd.DataFrame(index=df_a.index)
    out["r_sp500"] = r_sp
    out["r_gdaxi"] = r_dax
    out["spread"] = d
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["z_score"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ancla_barras, hold_max):
    _, _, _, _, _, z = _zscore_components(df_a, df_b, ventana, ancla_barras)

    idx = df_a.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_operacion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                estado = 1
                barras_en_operacion = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                estado = -1
                barras_en_operacion = 0

        elif estado == 1:
            barras_en_operacion += 1
            if abs(zi) < umbral_salida or barras_en_operacion >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_operacion = 0

        elif estado == -1:
            barras_en_operacion += 1
            if abs(zi) < umbral_salida or barras_en_operacion >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_operacion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto