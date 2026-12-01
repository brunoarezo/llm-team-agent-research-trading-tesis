import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (3, 12, "int"),
    "vol_n": (100, 400, "int"),
    "umbral": (0.8, 3.0, "float"),
    "rev_frac": (0.3, 0.8, "float"),
    "hold_bars": (6, 30, "int"),
}


def _spread_and_shock(df_a, df_b, m, vol_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).reindex(df_a.index)

    d = s - s.shift(m)

    ds1 = s.diff(1)
    sigma = ds1.rolling(vol_n, min_periods=vol_n).std()

    return s, d, sigma


def indicators(df_a, df_b, m, vol_n, umbral, rev_frac, hold_bars):
    s, d, sigma = _spread_and_shock(df_a, df_b, m, vol_n)

    umbral_abs = umbral * sigma * math.sqrt(m)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["shock"] = d
    out["sigma_paso"] = sigma
    out["umbral_absoluto"] = umbral_abs
    out["shock_normalizado"] = d / (sigma * math.sqrt(m))
    return out


def generate_signals(df_a, df_b, m, vol_n, umbral, rev_frac, hold_bars):
    s, d, sigma = _spread_and_shock(df_a, df_b, m, vol_n)
    umbral_abs = umbral * sigma * math.sqrt(m)

    valid = umbral_abs.notna() & d.notna() & s.notna()

    cond_barato = valid & (d <= -umbral_abs)
    cond_caro = valid & (d >= umbral_abs)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    s_vals = s.values
    d_vals = d.values
    cond_barato_vals = cond_barato.values
    cond_caro_vals = cond_caro.values

    en_largo = False
    en_corto = False
    entry_bar = -1
    entry_spread = np.nan
    entry_shock = np.nan

    for i in range(n):
        s_i = s_vals[i]
        d_i = d_vals[i]

        if en_largo:
            salir = False
            recorrido = s_i - entry_spread
            objetivo_recorrido = -entry_shock * rev_frac
            if not np.isnan(entry_shock):
                if entry_shock < 0 and recorrido >= objetivo_recorrido:
                    salir = True
            if (i - entry_bar) >= hold_bars:
                salir = True
            if not np.isnan(entry_shock) and entry_shock < 0:
                if (s_i - entry_spread) <= entry_shock * (1.0):
                    salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                entry_bar = -1
                entry_spread = np.nan
                entry_shock = np.nan

        elif en_corto:
            salir = False
            recorrido = s_i - entry_spread
            objetivo_recorrido = -entry_shock * rev_frac
            if not np.isnan(entry_shock):
                if entry_shock > 0 and recorrido <= objetivo_recorrido:
                    salir = True
            if (i - entry_bar) >= hold_bars:
                salir = True
            if not np.isnan(entry_shock) and entry_shock > 0:
                if (s_i - entry_spread) >= entry_shock * (1.0):
                    salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                entry_bar = -1
                entry_spread = np.nan
                entry_shock = np.nan

        if not en_largo and not en_corto:
            if cond_barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                entry_bar = i
                entry_spread = s_i
                entry_shock = d_i
            elif cond_caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                entry_bar = i
                entry_spread = s_i
                entry_shock = d_i

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto