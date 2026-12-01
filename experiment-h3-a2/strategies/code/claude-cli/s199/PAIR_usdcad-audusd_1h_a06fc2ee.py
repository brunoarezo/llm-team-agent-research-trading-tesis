import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "tic_mult": (1.0, 3.0, "float"),
    "hold_max": (4, 24, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, tic_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a + log_b

    media_s = s.rolling(window=z_n, min_periods=z_n).mean()
    std_s = s.rolling(window=z_n, min_periods=z_n).std()
    z = (s - media_s) / std_s

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_medio = (vol_a + vol_b) / 2.0
    vol_medio_media = vol_medio.rolling(window=z_n, min_periods=z_n).mean()
    ratio_tics = vol_medio / vol_medio_media
    filtro_tics = ratio_tics > tic_mult

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media_s"] = media_s
    out["std_s"] = std_s
    out["z"] = z
    out["vol_medio"] = vol_medio
    out["vol_medio_media"] = vol_medio_media
    out["ratio_tics"] = ratio_tics
    out["filtro_tics"] = filtro_tics
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, tic_mult, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, tic_mult, hold_max)

    z_vals = ind["z"].to_numpy(copy=True)
    filtro_vals = ind["filtro_tics"].to_numpy(copy=True)

    entrada_largo_cruda = np.where(
        np.isnan(z_vals), False, (z_vals < -z_entrada) & filtro_vals
    )
    entrada_corto_cruda = np.where(
        np.isnan(z_vals), False, (z_vals > z_entrada) & filtro_vals
    )

    n = len(z_vals)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    hold_max_int = int(round(hold_max))
    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z_vals[i]

        if posicion == 0:
            if entrada_largo_cruda[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo[i] = True
            elif entrada_corto_cruda[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto[i] = True
        else:
            barras_en_pos += 1
            z_valido = not np.isnan(z_i)
            salir_por_reversion = z_valido and abs(z_i) < z_salida
            salir_por_tiempo = barras_en_pos >= hold_max_int

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto