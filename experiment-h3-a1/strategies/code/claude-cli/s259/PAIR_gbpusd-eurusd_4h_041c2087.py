import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "amplitud_min": (0.05, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    amplitud = desv * 100.0
    return spread, media, desv, z, amplitud


def indicators(df_a, df_b, ventana, z_entrada, z_salida, amplitud_min, hold_max):
    spread, media, desv, z, amplitud = _spread_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["amplitud_pct"] = amplitud
    out["amplitud_ok"] = amplitud > amplitud_min
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, amplitud_min, hold_max):
    spread, media, desv, z, amplitud = _spread_z(df_a, df_b, ventana)

    valido = z.notna() & amplitud.notna()
    amplitud_ok = valido & (amplitud > amplitud_min)

    barato = valido & amplitud_ok & (z < -z_entrada)
    caro = valido & amplitud_ok & (z > z_entrada)
    cerca_centro = valido & (z.abs() < z_salida)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()
    salida_arr = cerca_centro.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_arr[i] or barras_en_pos >= hold_max:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_arr[i] or barras_en_pos >= hold_max:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if barato_arr[i]:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_arr[i]:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto