import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (30, 150, "int"),
    "entrada_z": (1.2, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _ratio(df_a, df_b):
    # euro/franco implícito: eurusd * usdchf ~ eurchf sintético
    return df_a["close"] * df_b["close"]


def indicators(df_a, df_b, ventana_z, entrada_z, salida_z, hold_max):
    ratio = _ratio(df_a, df_b)
    log_ratio = np.log(ratio)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desviacion = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (log_ratio - media) / desviacion.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, entrada_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana_z, entrada_z, salida_z, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -entrada_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi >= entrada_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi >= -salida_z or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi <= salida_z or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto