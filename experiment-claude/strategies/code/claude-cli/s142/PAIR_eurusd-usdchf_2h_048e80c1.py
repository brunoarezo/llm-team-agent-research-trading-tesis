import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (10, 150, "int"),
    "pct_min_vol": (10.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, pct_min_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv

    # Percentil histórico (causal) de la propia desviación estándar,
    # calculado sobre las últimas 500 barras (sin usar datos futuros).
    pctl = desv.rolling(window=500, min_periods=ventana).quantile(pct_min_vol / 100.0)
    vol_suficiente = desv > pctl

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pctl_desv"] = pctl
    out["vol_suficiente"] = vol_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, pct_min_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, pct_min_vol)
    z = ind["z"]
    vol_ok = ind["vol_suficiente"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if pos == 0:
            if vi and zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif vi and zi >= umbral_z:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto