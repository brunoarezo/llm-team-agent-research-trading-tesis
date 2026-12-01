import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "min_amplitud": (0.0005, 0.02, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, min_amplitud, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, min_amplitud, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, min_amplitud, hold_max)
    z = ind["z"]
    desv = ind["desv_spread"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    desv_vals = desv.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zt = z_vals[i]
        dt = desv_vals[i]

        if np.isnan(zt) or np.isnan(dt):
            continue

        amplitud_ok = dt > min_amplitud

        if posicion == 1:
            barras_en_pos += 1
            if abs(zt) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == -1:
            barras_en_pos += 1
            if abs(zt) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        # posicion == 0: buscar entrada, solo si la amplitud supera el coste
        if amplitud_ok and zt < -z_entrada:
            entradas_largo.iloc[i] = True
            posicion = 1
            barras_en_pos = 0
        elif amplitud_ok and zt > z_entrada:
            entradas_corto.iloc[i] = True
            posicion = -1
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto