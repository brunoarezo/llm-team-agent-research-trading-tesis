import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_win": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_stats(df_a, df_b, ma_win):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(ma_win, min_periods=ma_win).mean()
    desvio = log_ratio.rolling(ma_win, min_periods=ma_win).std()
    zscore = (log_ratio - media) / desvio.replace(0.0, np.nan)
    return log_ratio, media, desvio, zscore


def indicators(df_a, df_b, ma_win, z_entry, z_exit, stop_z, hold_max):
    log_ratio, media, desvio, zscore = _spread_stats(df_a, df_b, ma_win)
    out = pd.DataFrame({
        "log_ratio": log_ratio,
        "media": media,
        "desvio": desvio,
        "zscore": zscore,
        "zscore_prev": zscore.shift(1),
    })
    return out


def generate_signals(df_a, df_b, ma_win, z_entry, z_exit, stop_z, hold_max):
    log_ratio, media, desvio, zscore = _spread_stats(df_a, df_b, ma_win)
    log_ratio_prev = log_ratio.shift(1)
    zscore_prev = zscore.shift(1)

    valid = zscore.notna() & zscore_prev.notna()

    # Confirmación: la barra previa estaba más lejos de la media que la actual
    # (la dislocación ya ocurrió y empieza a corregir).
    confirm_largo = log_ratio_prev > log_ratio
    confirm_corto = log_ratio_prev < log_ratio

    entradas_largo_raw = valid & (zscore < -z_entry) & confirm_largo
    entradas_corto_raw = valid & (zscore > z_entry) & confirm_corto

    # Salidas por reversión a la media (cruce del umbral de salida)
    exit_largo_mean = valid & (zscore >= -z_exit)
    exit_corto_mean = valid & (zscore <= z_exit)

    # Salidas por ruptura de la relación (extensión más allá del stop)
    exit_largo_stop = valid & (zscore <= -stop_z)
    exit_corto_stop = valid & (zscore >= stop_z)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = zscore.iloc[i]
        if pd.isna(z):
            continue

        salida_emitida = False

        if posicion == 1:
            barras_en_pos += 1
            # Giro directo: si hoy aparece señal de entrada corta, cerramos
            # el largo en esta misma barra antes de poder abrir el corto.
            giro_a_corto = entradas_corto_raw.iloc[i]
            if (exit_largo_mean.iloc[i] or exit_largo_stop.iloc[i]
                    or barras_en_pos >= hold_max or giro_a_corto):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                salida_emitida = True

        elif posicion == -1:
            barras_en_pos += 1
            giro_a_largo = entradas_largo_raw.iloc[i]
            if (exit_corto_mean.iloc[i] or exit_corto_stop.iloc[i]
                    or barras_en_pos >= hold_max or giro_a_largo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                salida_emitida = True

        if posicion == 0:
            # Tras una posible salida en esta misma barra, se puede abrir
            # la nueva posición en la misma barra (nunca largo y corto a la vez).
            if entradas_largo_raw.iloc[i] and not entradas_corto_raw.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_raw.iloc[i] and not entradas_largo_raw.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
            # si ambas raw son simultáneamente true (caso degenerado), no se abre nada

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto