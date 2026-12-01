import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_n": (10, 100, "int"),
    "vol_pct": (0.3, 0.8, "float"),
}


def _spread_stats(df_a, df_b, lookback, vol_n):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(lookback, min_periods=lookback).mean()
    desv = s.rolling(lookback, min_periods=lookback).std()
    z = (s - media) / desv

    ds = s.diff()
    vol_s = ds.rolling(vol_n, min_periods=vol_n).std()

    vol_rank = vol_s.rolling(500, min_periods=vol_n).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    return s, media, desv, z, vol_s, vol_rank


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_n, vol_pct):
    s, media, desv, z, vol_s, vol_rank = _spread_stats(df_a, df_b, lookback, vol_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["vol_spread"] = vol_s
    out["vol_rank"] = vol_rank
    out["regimen_ok"] = vol_rank < vol_pct
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_n, vol_pct):
    s, media, desv, z, vol_s, vol_rank = _spread_stats(df_a, df_b, lookback, vol_n)

    regimen_ok = vol_rank < vol_pct
    valido = z.notna() & vol_rank.notna()

    entradas_largo = valido & regimen_ok & (z < -z_entry)
    entradas_corto = valido & regimen_ok & (z > z_entry)

    salidas_largo = valido & (z >= -z_exit)
    salidas_corto = valido & (z <= z_exit)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto