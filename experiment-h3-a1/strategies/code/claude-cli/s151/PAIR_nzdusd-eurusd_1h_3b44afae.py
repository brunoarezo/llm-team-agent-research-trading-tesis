import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "min_disp": (0.0005, 0.01, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, min_disp):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, min_disp):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max, min_disp)
    z_vals = ind["z"].values
    desv_vals = ind["desv"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zt = z_vals[i]
        dt = desv_vals[i]

        if np.isnan(zt) or np.isnan(dt):
            continue

        if posicion == 0:
            amplitud_ok = dt > min_disp
            if amplitud_ok and zt < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif amplitud_ok and zt > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion = abs(zt) < z_out
            tiempo_agotado = barras_en_posicion >= hold_max

            if posicion == 1 and (reversion or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto