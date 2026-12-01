import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (15, 180, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_filter_mult": (0.2, 0.8, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_filter_mult):
    # df_a = eurusd, df_b = usdchf
    idx = df_a.index

    log_a = np.log(df_a["close"]).reindex(idx)
    log_b = np.log(df_b["close"]).reindex(idx)

    # s = log(eurusd) - (-log(usdchf)) = log(eurusd) + log(usdchf)
    spread = log_a + log_b

    # Media y desviación rodantes calculadas SOLO con información pasada:
    # se calcula el rolling hasta la barra anterior (shift 1), nunca incluye
    # la barra actual en su propia normalización.
    media = spread.rolling(ventana, min_periods=ventana).mean().shift(1)
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0).shift(1)

    desv_safe = desv.where(desv > 0)
    z = (spread - media) / desv_safe

    # Filtro de régimen: la desviación rodante debe superar una fracción de
    # su propia mediana histórica (ventana fija de 250 barras), para evitar
    # operar el residuo cuando está anormalmente plano. desv ya está
    # rezagada respecto a spread, por lo que esta mediana no introduce
    # información futura.
    desv_mediana = desv.rolling(250, min_periods=50).median()
    filtro = desv > (desv_mediana * vol_filter_mult)

    out = pd.DataFrame(
        {
            "log_eurusd": log_a,
            "log_usdchf": log_b,
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "filtro": filtro,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_filter_mult):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_filter_mult)

    z_vals = ind["z"].to_numpy(dtype=float, copy=True)
    filtro_vals = ind["filtro"].fillna(False).to_numpy(dtype=bool, copy=True)

    n = len(z_vals)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if en_largo:
            barras_en_pos += 1
            if (abs(zi) < exit_z) or (barras_en_pos >= hold_max):
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if (abs(zi) < exit_z) or (barras_en_pos >= hold_max):
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        # Sin posición abierta: evaluar entradas (mutuamente excluyentes)
        if filtro_vals[i] and zi < -entry_z:
            entradas_largo_arr[i] = True
            en_largo = True
            barras_en_pos = 0
        elif filtro_vals[i] and zi > entry_z:
            entradas_corto_arr[i] = True
            en_corto = True
            barras_en_pos = 0

    idx = ind.index
    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto