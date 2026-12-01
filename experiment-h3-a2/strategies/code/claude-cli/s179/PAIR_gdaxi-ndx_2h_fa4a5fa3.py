import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_vol": (10, 100, "int"),
    "hold_max": (4, 40, "int"),
}


def _spread_zscore(df_a, df_b, ventana, ventana_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = ret_a.rolling(ventana_vol, min_periods=ventana_vol).std()
    vol_b = ret_b.rolling(ventana_vol, min_periods=ventana_vol).std()

    cumret_a = ret_a.rolling(ventana, min_periods=ventana).sum()
    cumret_b = ret_b.rolling(ventana, min_periods=ventana).sum()

    norm_a = cumret_a / (vol_a * np.sqrt(ventana))
    norm_b = cumret_b / (vol_b * np.sqrt(ventana))

    spread = norm_a - norm_b

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()

    zscore = (spread - spread_mean) / spread_std

    return norm_a, norm_b, spread, spread_mean, spread_std, zscore


def indicators(df_a, df_b, ventana, umbral_z, ventana_vol, hold_max):
    norm_a, norm_b, spread, spread_mean, spread_std, zscore = _spread_zscore(
        df_a, df_b, ventana, ventana_vol
    )

    out = pd.DataFrame(index=df_a.index)
    out["norm_ret_a"] = norm_a
    out["norm_ret_b"] = norm_b
    out["spread"] = spread
    out["spread_media"] = spread_mean
    out["spread_desv"] = spread_std
    out["zscore"] = zscore
    out["umbral_entrada_sup"] = umbral_z
    out["umbral_entrada_inf"] = -umbral_z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_vol, hold_max):
    _, _, _, _, _, zscore = _spread_zscore(df_a, df_b, ventana, ventana_vol)

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    # estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            continue

        if estado == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            cruce_cero = zi >= 0.0
            tiempo_agotado = barras_en_posicion >= hold_max
            if cruce_cero or tiempo_agotado:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            cruce_cero = zi <= 0.0
            tiempo_agotado = barras_en_posicion >= hold_max
            if cruce_cero or tiempo_agotado:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto