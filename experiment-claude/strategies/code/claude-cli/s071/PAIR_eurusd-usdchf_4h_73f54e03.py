import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "ventana_disp": (100, 400, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, ventana_disp, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread = log(eurusd) + log(usdchf) ~ log(eurchf)
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / sigma

    # Percentil 40 de la desviación estándar sobre las últimas ventana_disp barras (causal)
    disp_pctl40 = sigma.rolling(window=ventana_disp, min_periods=ventana_disp).quantile(0.4)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "disp_pctl40": disp_pctl40,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, ventana_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, ventana_disp, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy(copy=True)
    sigma = ind["sigma"].to_numpy(copy=True)
    disp = ind["disp_pctl40"].to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        si = sigma[i]
        di = disp[i]
        valido = not (math.isnan(zi) or math.isnan(si) or math.isnan(di))

        if posicion == 0:
            if valido and si > di and zi <= -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and si > di and zi >= umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (valido and zi >= -z_salida) or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and zi <= z_salida) or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto