import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "act_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, act_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    vol_a = df_a.loc[idx, "volume"].astype(float)
    vol_b = df_b.loc[idx, "volume"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    desvio = log_ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    zscore = (log_ratio - media) / desvio
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    vol_a_media = vol_a.rolling(window=z_win, min_periods=z_win).mean()
    vol_b_media = vol_b.rolling(window=z_win, min_periods=z_win).mean()

    actividad_a = (vol_a / vol_a_media).replace([np.inf, -np.inf], np.nan)
    actividad_b = (vol_b / vol_b_media).replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_log_ratio": media,
            "desvio_log_ratio": desvio,
            "zscore": zscore,
            "actividad_a": actividad_a,
            "actividad_b": actividad_b,
        },
        index=idx,
    )

    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, act_mult, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, act_mult, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"].to_numpy(dtype=float, copy=True)
    act_a = ind["actividad_a"].to_numpy(dtype=float, copy=True)
    act_b = ind["actividad_b"].to_numpy(dtype=float, copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z[i]
        a_i = act_a[i]
        b_i = act_b[i]
        z_valida = not math.isnan(z_i)

        acaba_de_salir = False

        if posicion == 1:
            barras_en_pos += 1
            salir = (z_valida and z_i >= -z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                acaba_de_salir = True
        elif posicion == -1:
            barras_en_pos += 1
            salir = (z_valida and z_i <= z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                acaba_de_salir = True

        if posicion == 0 and not acaba_de_salir:
            datos_validos = z_valida and (not math.isnan(a_i)) and (not math.isnan(b_i))
            if datos_validos:
                activa_a = a_i > act_mult
                activa_b = b_i > act_mult
                divergencia = activa_a != activa_b  # activa solo una de las dos patas

                if divergencia:
                    if z_i < -z_entrada:
                        entradas_largo[i] = True
                        posicion = 1
                        barras_en_pos = 0
                    elif z_i > z_entrada:
                        entradas_corto[i] = True
                        posicion = -1
                        barras_en_pos = 0

    return (
        pd.Series(entradas_largo, index=idx, name="entradas_largo"),
        pd.Series(salidas_largo, index=idx, name="salidas_largo"),
        pd.Series(entradas_corto, index=idx, name="entradas_corto"),
        pd.Series(salidas_corto, index=idx, name="salidas_corto"),
    )