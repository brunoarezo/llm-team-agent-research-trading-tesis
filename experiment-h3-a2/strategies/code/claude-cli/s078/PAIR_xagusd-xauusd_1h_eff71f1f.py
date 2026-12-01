import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_n": (4, 48, "int"),
    "vol_n": (10, 100, "int"),
    "umbral_d": (0.5, 3.5, "float"),
    "salida_d": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _norm_momentum(close, mom_n, vol_n):
    log_close = np.log(close)
    log_ret = log_close.diff()
    mom = log_close.diff(mom_n)
    vol = log_ret.rolling(vol_n).std()
    return mom / vol


def indicators(df_a, df_b, mom_n, vol_n, umbral_d, salida_d, hold_max):
    # df_a = xagusd (plata), df_b = xauusd (oro)
    r_ag_norm = _norm_momentum(df_a["close"], mom_n, vol_n)
    r_au_norm = _norm_momentum(df_b["close"], mom_n, vol_n)

    d = r_ag_norm - r_au_norm

    ag_vol = np.log(df_a["close"]).diff().rolling(vol_n).std()
    ag_vol_pct = ag_vol.rolling(500, min_periods=vol_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["r_ag_norm"] = r_ag_norm
    out["r_au_norm"] = r_au_norm
    out["d"] = d
    out["ag_vol"] = ag_vol
    out["ag_vol_pct"] = ag_vol_pct
    return out


def generate_signals(df_a, df_b, mom_n, vol_n, umbral_d, salida_d, hold_max):
    ind = indicators(df_a, df_b, mom_n, vol_n, umbral_d, salida_d, hold_max)
    d = ind["d"]
    ag_vol_pct = ind["ag_vol_pct"]

    valid = d.notna() & ag_vol_pct.notna()
    pct_vol_limit = 0.90

    barato = valid & (d < -umbral_d) & (ag_vol_pct <= pct_vol_limit)
    caro = valid & (d > umbral_d) & (ag_vol_pct <= pct_vol_limit)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    d_vals = d.values
    barato_vals = barato.values
    caro_vals = caro.values
    valid_vals = valid.values

    pos = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        dv = d_vals[i]
        v = valid_vals[i]

        if pos == 1:
            bars_in_pos += 1
            salir = (not v) or (dv > -salida_d) or (bars_in_pos >= hold_max)
            if salir:
                sl[i] = True
                pos = 0
                bars_in_pos = 0
        elif pos == -1:
            bars_in_pos += 1
            salir = (not v) or (dv < salida_d) or (bars_in_pos >= hold_max)
            if salir:
                sc[i] = True
                pos = 0
                bars_in_pos = 0

        if pos == 0:
            if barato_vals[i]:
                el[i] = True
                pos = 1
                bars_in_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                pos = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto