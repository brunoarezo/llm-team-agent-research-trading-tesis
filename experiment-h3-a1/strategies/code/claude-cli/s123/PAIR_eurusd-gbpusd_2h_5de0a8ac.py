import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max_barras": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max_barras):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max_barras):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max_barras)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin datos suficientes: no se puede evaluar condicion, se mantiene estado
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi >= umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max_barras:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max_barras:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto