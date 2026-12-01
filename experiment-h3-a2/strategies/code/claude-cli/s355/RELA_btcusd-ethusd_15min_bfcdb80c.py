import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "exp_mult": (1.2, 3.0, "float"),
}

_EXP_LEN = 8
_MED_LEN = 500
_HOLD_MAX = 200


def indicators(df_a, df_b, z_len, z_in, z_out, z_stop, exp_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    d = np.log(close_a) - np.log(close_b)

    media = d.rolling(z_len, min_periods=z_len).mean()
    sd = d.rolling(z_len, min_periods=z_len).std(ddof=0)
    z = (d - media) / sd.replace(0.0, np.nan)

    # cambios del spread y su dispersion reciente vs mediana historica
    dd = d.diff()
    sd_rec = dd.rolling(_EXP_LEN, min_periods=_EXP_LEN).std(ddof=0)
    sd_med = sd_rec.rolling(_MED_LEN, min_periods=_EXP_LEN).median()
    expansion_ratio = sd_rec / sd_med.replace(0.0, np.nan)
    dislocacion = expansion_ratio > exp_mult

    out = pd.DataFrame(index=d.index)
    out["d"] = d
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["sd_rec"] = sd_rec
    out["sd_med"] = sd_med
    out["expansion_ratio"] = expansion_ratio
    out["dislocacion"] = dislocacion

    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, z_stop, exp_mult):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, z_stop, exp_mult)
    z = ind["z"]
    dislocacion = ind["dislocacion"].fillna(False)

    valid = z.notna()

    cond_barato = valid & (z < -z_in) & dislocacion
    cond_caro = valid & (z > z_in) & dislocacion

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    cond_barato_vals = cond_barato.to_numpy()
    cond_caro_vals = cond_caro.to_numpy()
    valid_vals = valid.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        v = valid_vals[i]

        if en_largo:
            barras_en_pos += 1
            salir = False
            if v and (abs(zi) < z_out):
                salir = True
            elif v and (abs(zi) > z_stop):
                salir = True
            elif barras_en_pos >= _HOLD_MAX:
                salir = True
            if salir:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if v and (abs(zi) < z_out):
                salir = True
            elif v and (abs(zi) > z_stop):
                salir = True
            elif barras_en_pos >= _HOLD_MAX:
                salir = True
            if salir:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if cond_barato_vals[i]:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif cond_caro_vals[i]:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto