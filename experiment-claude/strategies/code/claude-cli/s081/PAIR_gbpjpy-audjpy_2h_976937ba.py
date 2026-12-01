import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (15, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "min_vol_ratio": (0.5, 1.5, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    desv_mediana = desv.rolling(250, min_periods=ventana).median()

    return idx, spread, media, desv, zscore, desv_mediana


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_vol_ratio):
    idx, spread, media, desv, zscore, desv_mediana = _spread_stats(df_a, df_b, ventana)

    vol_ok = desv > (desv_mediana * min_vol_ratio)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desv,
            "zscore": zscore,
            "desv_mediana_250": desv_mediana,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_vol_ratio):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_vol_ratio)
    idx = ind.index
    z = ind["zscore"].values
    vol_ok = ind["vol_ok"].values

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        voli = vol_ok[i]

        if np.isnan(zi) or not np.isfinite(zi):
            continue

        if position == 0:
            if voli and zi <= -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif voli and zi >= z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_salida or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_salida or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto