import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (40, 300, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_media, z_entrada, z_salida, hold_max):
    # df_a = eurusd, df_b = usdchf
    # log(eurusd) + log(usdchf) = log(EUR/USD * USD/CHF) = log(EUR/CHF sintetico)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    spread_media = spread.rolling(window=n_media, min_periods=n_media).mean()
    spread_std = spread.rolling(window=n_media, min_periods=n_media).std()
    zscore = (spread - spread_media) / spread_std

    return pd.DataFrame(
        {
            "spread": spread,
            "spread_media": spread_media,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=spread.index,
    )


def generate_signals(df_a, df_b, n_media, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_media, z_entrada, z_salida, hold_max)
    zscore = ind["zscore"]
    idx = zscore.index
    n = len(zscore)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.values

    posicion = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        if not np.isfinite(z):
            continue

        if posicion == 0:
            if z < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(z) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(z) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto