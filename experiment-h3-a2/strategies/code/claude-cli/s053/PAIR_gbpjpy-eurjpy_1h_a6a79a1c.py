import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 100, "int"),
    "z_stop": (2.0, 6.0, "float"),
}


def _spread_frame(df_a, df_b, ventana):
    """df_a = gbpjpy, df_b = eurjpy. Construye el spread log y sus estadísticos,
    usando solo información disponible hasta la barra actual (rolling, expanding)."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana).mean()
    desv = spread.rolling(ventana).std()
    zscore = (spread - media) / desv

    # Volatilidad realizada del spread (retornos del spread, no del nivel)
    vol_realizada = spread.diff().rolling(ventana).std()
    # Percentil alto de esa volatilidad, calculado solo con datos pasados
    # (expanding, no toda la serie): filtra rupturas estructurales del cruce.
    vol_umbral = vol_realizada.expanding(min_periods=ventana).quantile(0.85)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "vol_realizada": vol_realizada,
            "vol_umbral": vol_umbral,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, z_stop):
    return _spread_frame(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, z_stop):
    ind = _spread_frame(df_a, df_b, ventana)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["zscore"].to_numpy()
    vol = ind["vol_realizada"].to_numpy()
    vol_umb = ind["vol_umbral"].to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    n = len(idx)
    for t in range(n):
        zt = z[t]
        if np.isnan(zt):
            continue

        vol_ok = (not np.isnan(vol[t])) and (not np.isnan(vol_umb[t])) and (vol[t] < vol_umb[t])

        if posicion == 0:
            if vol_ok and zt <= -umbral_entrada:
                entradas_largo.iloc[t] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok and zt >= umbral_entrada:
                entradas_corto.iloc[t] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zt) < umbral_salida or barras_en_pos >= max_barras or zt <= -z_stop:
                salidas_largo.iloc[t] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zt) < umbral_salida or barras_en_pos >= max_barras or zt >= z_stop:
                salidas_corto.iloc[t] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto