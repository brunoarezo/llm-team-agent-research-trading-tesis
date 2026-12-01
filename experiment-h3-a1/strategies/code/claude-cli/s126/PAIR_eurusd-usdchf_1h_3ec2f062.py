import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "percentil_vol": (10, 50, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    spread, media, desv, z = _spread_stats(df_a, df_b, ventana)

    # percentil de la desviación típica sobre las últimas 500 barras (histórico, sin mirar al futuro)
    vol_percentil = desv.rolling(window=500, min_periods=ventana).quantile(percentil_vol / 100.0)
    vol_suficiente = desv > vol_percentil

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_percentil_30"] = vol_percentil
    out["vol_suficiente"] = vol_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol)
    z = ind["z"]
    vol_ok = ind["vol_suficiente"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valores = z.to_numpy()
    vol_valores = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_valores[i]
        vi = vol_valores[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto