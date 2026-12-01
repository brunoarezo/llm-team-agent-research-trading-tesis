import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_min": (0.3, 1.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r1 = np.log(close_a)
    r2 = np.log(close_b)

    s = r1 + r2

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    dist = (s - media) / desv

    vol_ref = desv.rolling(window=4 * ventana, min_periods=ventana).median()
    vol_activa = desv >= (vol_min * vol_ref)

    out = pd.DataFrame(index=df_a.index)
    out["r1"] = r1
    out["r2"] = r2
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["dist"] = dist
    out["vol_ref"] = vol_ref
    out["vol_activa"] = vol_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, vol_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, vol_min)

    dist = ind["dist"]
    vol_activa = ind["vol_activa"].fillna(False)

    n = len(dist)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valido = dist.notna()

    barato = valido & vol_activa & (dist <= -umbral_z)
    caro = valido & vol_activa & (dist >= umbral_z)

    cruce_cero = valido & (
        (dist.shift(1) > 0) & (dist <= 0)
        | (dist.shift(1) < 0) & (dist >= 0)
        | (dist.shift(1) == 0) & (dist == 0)
    )

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    dist_vals = dist.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()
    cruce_vals = cruce_cero.to_numpy()
    valido_vals = valido.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if cruce_vals[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_vals[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto