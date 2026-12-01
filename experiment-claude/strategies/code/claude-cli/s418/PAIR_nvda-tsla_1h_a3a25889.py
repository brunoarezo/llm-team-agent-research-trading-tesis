import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _log_ratio_zscore(df_a, df_b, ventana_z):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    zscore = (log_ratio - media) / desvio.replace(0.0, np.nan)

    vol_corta = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std(ddof=0)
    ventana_larga = ventana_z * 4
    rank_vol = vol_corta.rolling(window=ventana_larga, min_periods=ventana_larga).rank(pct=True)

    return idx, log_ratio, media, desvio, zscore, vol_corta, rank_vol


def indicators(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, log_ratio, media, desvio, zscore, vol_corta, rank_vol = _log_ratio_zscore(
        df_a, df_b, ventana_z
    )

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["desvio_log_ratio"] = desvio
    out["zscore"] = zscore
    out["vol_corta"] = vol_corta
    out["rank_vol_percentil"] = rank_vol
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, umbral_salida, hold_max):
    idx, log_ratio, media, desvio, zscore, vol_corta, rank_vol = _log_ratio_zscore(
        df_a, df_b, ventana_z
    )

    n = len(idx)
    zscore_vals = zscore.to_numpy(copy=True)
    rank_vol_vals = rank_vol.to_numpy(copy=True)

    no_ruptura = np.where(np.isnan(rank_vol_vals), False, rank_vol_vals < 0.9)
    valido = ~np.isnan(zscore_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = zscore_vals[i]
        es_valido = valido[i]
        filtro_vol = no_ruptura[i]

        if posicion == 0:
            if es_valido and filtro_vol:
                if z < -umbral_z:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif z > umbral_z:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            condicion_reversion = es_valido and (z >= -umbral_salida)
            condicion_tiempo = barras_en_posicion >= hold_max
            if condicion_reversion or condicion_tiempo:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            condicion_reversion = es_valido and (z <= umbral_salida)
            condicion_tiempo = barras_en_posicion >= hold_max
            if condicion_reversion or condicion_tiempo:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s