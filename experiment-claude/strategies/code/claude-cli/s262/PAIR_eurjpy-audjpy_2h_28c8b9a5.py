import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_mult": (0.5, 2.0, "float"),
}


def _spread_stats(df_a, df_b, lookback):
    r = np.log(df_a["close"] / df_b["close"])
    media = r.rolling(window=lookback, min_periods=lookback).mean()
    desv = r.rolling(window=lookback, min_periods=lookback).std()
    z = (r - media) / desv
    return r, media, desv, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_mult):
    r, media, desv, z = _spread_stats(df_a, df_b, lookback)

    ventana_mediana = 4 * lookback
    desv_mediana = desv.rolling(window=ventana_mediana, min_periods=ventana_mediana).median()
    vol_activa = desv > (desv_mediana * vol_mult)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_activa"] = vol_activa
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_mult):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max, vol_mult)
    z = ind["z"]
    vol_activa = ind["vol_activa"].fillna(False)

    valido = z.notna() & ind["desv_mediana"].notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    vol_vals = vol_activa.values
    valido_vals = valido.values
    n = len(df_a.index)

    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        ok = valido_vals[i] and not np.isnan(zi)

        if en_largo or en_corto:
            barras_en_pos += 1

        if en_largo:
            if (ok and abs(zi) <= exit_z) or barras_en_pos >= hold_max:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            if (ok and abs(zi) <= exit_z) or barras_en_pos >= hold_max:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and ok and vol_vals[i]:
            if zi <= -entry_z:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi >= entry_z:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto