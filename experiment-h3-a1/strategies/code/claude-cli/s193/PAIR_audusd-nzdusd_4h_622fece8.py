import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (3.0, 6.0, "float"),
    "barras_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, barras_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - spread_mean) / spread_std.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "log_audusd": log_a,
            "log_nzdusd": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, barras_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, barras_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 sin posicion, 1 largo spread (compra A vende B), -1 corto spread
    barras_en_posicion = 0
    z_prev = np.nan

    for i in range(n):
        z_i = z.iloc[i]

        if np.isnan(z_i):
            z_prev = z_i
            continue

        if posicion == 0:
            prev_below = (not np.isnan(z_prev)) and (z_prev < -z_entrada)
            prev_above = (not np.isnan(z_prev)) and (z_prev > z_entrada)
            cruza_abajo = (z_i < -z_entrada) and (not prev_below)
            cruza_arriba = (z_i > z_entrada) and (not prev_above)

            if cruza_abajo:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruza_arriba:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cruce_cero = (not np.isnan(z_prev)) and (
                (z_prev > 0 and z_i <= 0) or (z_prev < 0 and z_i >= 0)
            )
            dislocacion = abs(z_i) > z_salida
            tiempo_agotado = barras_en_posicion >= barras_max

            if cruce_cero or dislocacion or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        z_prev = z_i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto