import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (3, 20, "int"),
    "vol_n": (20, 200, "int"),
    "d_in": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "hora_ini": (0, 12, "int"),
}


def _sesion_valida(index, hora_ini):
    hora_fin = (hora_ini + 14) % 24
    horas = index.hour
    if hora_ini <= hora_fin:
        return (horas >= hora_ini) & (horas <= hora_fin)
    else:
        return (horas >= hora_ini) | (horas <= hora_fin)


def indicators(df_a, df_b, k, vol_n, d_in, hold_max, hora_ini):
    # df_a = xagusd, df_b = xauusd (por convención de esta estrategia,
    # A es la plata y B es el oro; el motor solo usa el orden de señales
    # largo/corto del spread, no de qué instrumento es "A" o "B")
    close_ag = df_a["close"]
    close_au = df_b["close"]

    log_ag = np.log(close_ag)
    log_au = np.log(close_au)

    r_ag = log_ag - log_ag.shift(k)
    r_au = log_au - log_au.shift(k)

    d = r_ag - r_au
    d_std = d.rolling(vol_n, min_periods=vol_n).std(ddof=0)

    dz = d / d_std

    sesion_ok = pd.Series(_sesion_valida(d.index, hora_ini), index=d.index)

    out = pd.DataFrame(index=d.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["d"] = d
    out["d_std"] = d_std
    out["dz"] = dz
    out["sesion_ok"] = sesion_ok
    return out


def generate_signals(df_a, df_b, k, vol_n, d_in, hold_max, hora_ini):
    ind = indicators(df_a, df_b, k, vol_n, d_in, hold_max, hora_ini)
    dz = ind["dz"]
    sesion_ok = ind["sesion_ok"]

    idx = dz.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    dz_vals = dz.to_numpy()
    sesion_vals = sesion_ok.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        val = dz_vals[i]
        valido = sesion_vals[i] and not np.isnan(val)

        if en_largo:
            barras_en_pos += 1
            cruce_cero = valido and val >= 0.0
            if cruce_cero or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            cruce_cero = valido and val <= 0.0
            if cruce_cero or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and valido:
            if val < -d_in:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif val > d_in:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto