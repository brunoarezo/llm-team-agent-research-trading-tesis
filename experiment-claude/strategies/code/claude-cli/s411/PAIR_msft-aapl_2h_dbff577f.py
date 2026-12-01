import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 0.8, "float"),
    "vol_min_mult": (0.5, 1.5, "float"),
    "hold_max": (8, 70, "int"),
}


def _spread_stats(df_a, df_b, z_window):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_window, min_periods=z_window).mean()
    desv = spread.rolling(window=z_window, min_periods=z_window).std()
    z = (spread - media) / desv

    vol_mediana = desv.rolling(window=250, min_periods=50).median()

    return spread, media, desv, z, vol_mediana, common_idx


def indicators(df_a, df_b, z_window, z_entrada, z_salida, vol_min_mult, hold_max):
    spread, media, desv, z, vol_mediana, common_idx = _spread_stats(df_a, df_b, z_window)

    out = pd.DataFrame(index=common_idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = desv / vol_mediana
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, vol_min_mult, hold_max):
    spread, media, desv, z, vol_mediana, common_idx = _spread_stats(df_a, df_b, z_window)

    vol_ok = (desv >= vol_min_mult * vol_mediana) & vol_mediana.notna()
    z_valido = z.notna()

    entradas_largo = z_valido & vol_ok & (z <= -z_entrada)
    entradas_corto = z_valido & vol_ok & (z >= z_entrada)

    # Asegurar exclusividad mutua en entradas (no deberían solaparse nunca,
    # pero se garantiza explícitamente)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = z_valido & (z >= -z_salida)
    salidas_corto = z_valido & (z <= z_salida)

    # hold_max: forzar salida tras hold_max barras en posición, contando
    # desde la última entrada (sin usar información futura: se construye
    # secuencialmente hacia adelante).
    n = len(common_idx)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    force_exit_largo = np.zeros(n, dtype=bool)
    force_exit_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if pos == 1:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= hold_max:
                if not salidas_largo_arr[i]:
                    force_exit_largo[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= hold_max:
                if not salidas_corto_arr[i]:
                    force_exit_corto[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0:
            if entradas_largo_arr[i]:
                pos = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                pos = -1
                barras_en_pos = 0

    salidas_largo = salidas_largo | pd.Series(force_exit_largo, index=common_idx)
    salidas_corto = salidas_corto | pd.Series(force_exit_corto, index=common_idx)

    # Exclusividad final entre las cuatro series en la misma barra
    entradas_largo = entradas_largo & ~entradas_corto
    salidas_largo = salidas_largo & ~entradas_corto
    salidas_corto = salidas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto