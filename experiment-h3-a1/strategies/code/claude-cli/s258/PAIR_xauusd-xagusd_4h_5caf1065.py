import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_largo": (300, 600, "int"),
    "z_entrada": (1.5, 3.0, "float"),
    "z_salida": (0.2, 1.0, "float"),
    "disp_mult": (1.3, 3.0, "float"),
    "hold_max": (40, 240, "int"),
}


def _compute_core(df_a, df_b, lookback_largo, disp_mult):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=lookback_largo, min_periods=lookback_largo).mean()
    std = spread.rolling(window=lookback_largo, min_periods=lookback_largo).std()
    z = (spread - media) / std

    disp_n = max(2, lookback_largo // 20)
    ret_a = log_a - log_a.shift(disp_n)
    ret_b = log_b - log_b.shift(disp_n)

    plata_domina = ret_b.abs() > (disp_mult * ret_a.abs())

    return spread, media, std, z, ret_a, ret_b, plata_domina


def indicators(df_a, df_b, lookback_largo, z_entrada, z_salida, disp_mult, hold_max):
    spread, media, std, z, ret_a, ret_b, plata_domina = _compute_core(
        df_a, df_b, lookback_largo, disp_mult
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_larga"] = media
    out["std_larga"] = std
    out["zscore"] = z
    out["ret_a_disp"] = ret_a
    out["ret_b_disp"] = ret_b
    out["plata_domina"] = plata_domina
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, lookback_largo, z_entrada, z_salida, disp_mult, hold_max):
    spread, media, std, z, ret_a, ret_b, plata_domina = _compute_core(
        df_a, df_b, lookback_largo, disp_mult
    )

    valido = z.notna() & plata_domina.notna()

    entradas_largo = valido & (z < -z_entrada) & plata_domina
    entradas_corto = valido & (z > z_entrada) & plata_domina

    # Excluyentes por construcción: z no puede ser simultáneamente < -umbral y > umbral.
    # Se refuerza explícitamente por seguridad.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo_z = z.notna() & (z >= -z_salida)
    salidas_corto_z = z.notna() & (z <= z_salida)

    # Salida forzosa por tiempo máximo en posición, calculada de forma causal
    # simulando el conteo de barras desde la última entrada.
    n = len(z)
    idx = z.index
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    barras_en_largo = 0
    en_corto = False
    barras_en_corto = 0

    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    salidas_largo_z_arr = salidas_largo_z.values
    salidas_corto_z_arr = salidas_corto_z.values
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_largo += 1
            forzar = barras_en_largo >= hold_max
            if salidas_largo_z_arr[i] or forzar:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_largo = 0
        if en_corto:
            barras_en_corto += 1
            forzar = barras_en_corto >= hold_max
            if salidas_corto_z_arr[i] or forzar:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_corto = 0

        if not en_largo and entradas_largo_arr[i] and not en_corto:
            en_largo = True
            barras_en_largo = 0
        if not en_corto and entradas_corto_arr[i] and not en_largo:
            en_corto = True
            barras_en_corto = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto