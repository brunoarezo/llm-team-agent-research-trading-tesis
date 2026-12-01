import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_cap": (1.1, 2.5, "float"),
    "hold_max": (10, 120, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df_a, df_b, lookback, z_entry, atr_n, vol_cap, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    d = np.log(a["close"]) - np.log(b["close"])
    media = d.rolling(lookback, min_periods=lookback).mean()
    desv = d.rolling(lookback, min_periods=lookback).std()
    z = (d - media) / desv.replace(0, np.nan)

    atr = _atr(a, atr_n)
    atr_med = atr.rolling(120, min_periods=120).median()
    atr_ratio = atr / atr_med.replace(0, np.nan)

    regimen_ok = atr_ratio < vol_cap
    choque = atr_ratio > (2.0 * vol_cap / vol_cap) * 1.0  # placeholder overwritten below

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr"] = atr
    out["atr_mediana120"] = atr_med
    out["atr_ratio"] = atr_ratio
    out["regimen_ok"] = regimen_ok
    out["choque"] = atr_ratio > 2.0
    return out


def generate_signals(df_a, df_b, lookback, z_entry, atr_n, vol_cap, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, atr_n, vol_cap, hold_max)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)
    choque = ind["choque"].fillna(False)
    valido = z.notna() & ind["atr_ratio"].notna()

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    barato = valido & (z < -z_entry) & regimen_ok
    caro = valido & (z > z_entry) & regimen_ok

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    reversion = z.abs() < 0.25

    n = len(ind)
    z_vals = z.values
    reversion_vals = reversion.values
    choque_vals = choque.values
    valido_vals = valido.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo_arr = entradas_largo.values.copy()
    ent_corto_arr = entradas_corto.values.copy()

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            forzar = choque_vals[i] if valido_vals[i] else False
            if (valido_vals[i] and reversion_vals[i]) or barras_en_pos >= hold_max or forzar:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
                ent_largo_arr[i] = False
                ent_corto_arr[i] = False
                continue
        elif en_corto:
            barras_en_pos += 1
            forzar = choque_vals[i] if valido_vals[i] else False
            if (valido_vals[i] and reversion_vals[i]) or barras_en_pos >= hold_max or forzar:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0
                ent_largo_arr[i] = False
                ent_corto_arr[i] = False
                continue

        if not en_largo and not en_corto:
            if ent_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
                ent_corto_arr[i] = False
            elif ent_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0
                ent_largo_arr[i] = False
        else:
            ent_largo_arr[i] = False
            ent_corto_arr[i] = False

    entradas_largo = pd.Series(ent_largo_arr, index=ind.index)
    entradas_corto = pd.Series(ent_corto_arr, index=ind.index)
    salidas_largo = pd.Series(sal_largo, index=ind.index)
    salidas_corto = pd.Series(sal_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto