import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_vol": (5, 50, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_core(df_a, df_b, ventana, ventana_vol, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # s = log(eurusd) + log(usdchf) ~ log(eurchf)
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv

    # volatilidad reciente de los retornos del spread
    ret_s = s.diff()
    vol_reciente = ret_s.rolling(window=ventana_vol, min_periods=ventana_vol).std(ddof=0)
    vol_mediana = vol_reciente.rolling(window=ventana, min_periods=ventana).median()

    return s, media, desv, z, vol_reciente, vol_mediana


def indicators(df_a, df_b, ventana, ventana_vol, entry_z, exit_z, hold_max):
    s, media, desv, z, vol_reciente, vol_mediana = _compute_core(
        df_a, df_b, ventana, ventana_vol, entry_z, exit_z, hold_max
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["vol_reciente"] = vol_reciente
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_reciente / vol_mediana
    return out


def generate_signals(df_a, df_b, ventana, ventana_vol, entry_z, exit_z, hold_max):
    s, media, desv, z, vol_reciente, vol_mediana = _compute_core(
        df_a, df_b, ventana, ventana_vol, entry_z, exit_z, hold_max
    )

    vol_cap = 1.8  # tope fijo de dilatación de volatilidad reciente vs su mediana histórica

    valid = z.notna() & vol_reciente.notna() & vol_mediana.notna() & (vol_mediana > 0)

    vol_ratio = vol_reciente / vol_mediana
    filtro_vol = valid & (vol_ratio <= vol_cap)

    spread_barato = valid & filtro_vol & (z < -entry_z)
    spread_caro = valid & filtro_vol & (z > entry_z)

    n = len(s)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    barato_vals = spread_barato.values
    caro_vals = spread_caro.values
    valid_vals = valid.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            # sin datos suficientes para evaluar; mantiene estado sin señales nuevas
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            zi = z_vals[i]
            reversion = (not np.isnan(zi)) and (abs(zi) < exit_z)
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            zi = z_vals[i]
            reversion = (not np.isnan(zi)) and (abs(zi) < exit_z)
            tiempo_agotado = barras_en_pos >= hold_max
            if reversion or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto