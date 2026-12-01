import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "mult_drift": (0.5, 3.0, "float"),
    "hold_max": (24, 400, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].copy()
    close_b = close_b.loc[idx].copy()

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).copy()
    spread.name = "spread"

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    ventana_larga = int(ventana * 4)
    media_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).std(ddof=0)

    desv_segura = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_segura

    desv_larga_segura = desv_larga.replace(0.0, np.nan)
    deriva = (media - media_larga).abs() / desv_larga_segura

    return idx, spread, media, desv, media_larga, desv_larga, z, deriva


def indicators(df_a, df_b, ventana, z_entrada, z_salida, mult_drift, hold_max):
    idx, spread, media, desv, media_larga, desv_larga, z, deriva = _spread_stats(
        df_a, df_b, ventana
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["deriva_z"] = deriva

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, mult_drift, hold_max):
    idx, spread, media, desv, media_larga, desv_larga, z, deriva = _spread_stats(
        df_a, df_b, ventana
    )

    z_valido = z.notna()
    deriva_valida = deriva.notna()
    filtro_no_deriva = (deriva <= mult_drift) & deriva_valida

    spread_barato = (z <= -z_entrada) & z_valido & filtro_no_deriva
    spread_caro = (z >= z_entrada) & z_valido & filtro_no_deriva

    dentro_banda = (z.abs() <= z_salida) & z_valido

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    barato_arr = spread_barato.to_numpy()
    caro_arr = spread_caro.to_numpy()
    dentro_arr = dentro_banda.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if barato_arr[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_arr[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if dentro_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if dentro_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto