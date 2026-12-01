import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "q": (1.2, 4.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def _preparar(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r = np.log(a["close"]) - np.log(b["close"])
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv

    vol_a_media = a["volume"].rolling(ventana, min_periods=ventana).mean()
    vol_b_media = b["volume"].rolling(ventana, min_periods=ventana).mean()
    ratio_a = a["volume"] / vol_a_media
    ratio_b = b["volume"] / vol_b_media

    weekday = idx.weekday
    hour = idx.hour
    fin_de_semana = pd.Series(weekday >= 5, index=idx)
    baja_liquidez = pd.Series((hour >= 21) | (hour < 1), index=idx)
    excluido = fin_de_semana | baja_liquidez

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ratio_vol_a"] = ratio_a
    out["ratio_vol_b"] = ratio_b
    out["excluido"] = excluido
    return out


def indicators(df_a, df_b, ventana, z_in, z_out, q, z_stop):
    return _preparar(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, z_in, z_out, q, z_stop):
    ind = _preparar(df_a, df_b, ventana)

    z = ind["z"]
    valido = z.notna() & ind["desv"].notna() & (ind["desv"] > 0) & (~ind["excluido"])

    spike_a = ind["ratio_vol_a"] >= q
    spike_b = ind["ratio_vol_b"] >= q
    # asimetría de flujo: una pata dispara ticks, la otra no (XOR)
    asimetria = spike_a ^ spike_b

    condicion = valido & asimetria

    entradas_largo = condicion & (z < -z_in)
    entradas_corto = condicion & (z > z_in)

    # salidas: reversión completada (|z| < z_out) o repricing real de EUR/GBP (|z| > z_stop)
    salidas_largo = z.notna() & ((z > -z_out) | (z < -z_stop))
    salidas_corto = z.notna() & ((z < z_out) | (z > z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto