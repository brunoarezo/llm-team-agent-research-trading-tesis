import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (40, 400, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_media": (150, 900, "int"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (60, 600, "int"),
}


def indicators(df_a, df_b, n_z, umbral_z, n_media, umbral_salida, hold_max):
    # Spread en log-precio entre las dos divisas del par (audusd - nzdusd).
    spread = np.log(df_a["close"]) - np.log(df_b["close"])

    # Media y desviación del spread sobre la ventana "de varias semanas" (n_z).
    spread_mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(window=n_z, min_periods=n_z).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Media larga "de meses" (n_media) usada como ancla estructural, y su
    # pendiente reciente (diferencia causal sobre una fracción de la propia
    # ventana), que sirve de filtro contra deriva del residuo.
    media_larga = spread.rolling(window=n_media, min_periods=n_media).mean()
    paso_pendiente = max(1, n_media // 4)
    pendiente_media = media_larga.diff(paso_pendiente)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["media_larga"] = media_larga
    out["pendiente_media"] = pendiente_media
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, n_media, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_z, umbral_z, n_media, umbral_salida, hold_max)

    idx = ind.index
    z_vals = ind["zscore"].to_numpy()
    p_vals = ind["pendiente_media"].to_numpy()
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    estado = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    barras_en_posicion = 0

    for i in range(n):
        z = z_vals[i]
        p = p_vals[i]
        if np.isnan(z):
            continue

        if estado == 0:
            # Spread barato: reversión al alza esperada, solo si la media
            # larga no está cayendo (evita entrar contra deriva estructural).
            entra_largo = (z < -umbral_z) and (not np.isnan(p)) and (p >= 0.0)
            # Spread caro: condición simétrica.
            entra_corto = (z > umbral_z) and (not np.isnan(p)) and (p <= 0.0)

            if entra_largo:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif entra_corto:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0

        elif estado == 1:
            barras_en_posicion += 1
            if (z >= -umbral_salida) or (barras_en_posicion >= hold_max):
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

        elif estado == -1:
            barras_en_posicion += 1
            if (z <= umbral_salida) or (barras_en_posicion >= hold_max):
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto