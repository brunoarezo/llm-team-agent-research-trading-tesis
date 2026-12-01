import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (5, 9, "int"),
    "ancho": (2, 6, "int"),
    "n_ma": (10, 40, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "n_tend": (30, 100, "int"),
}


def indicators(df, hora_ini, ancho, n_ma, k_sigma, n_tend):
    close = df["close"]

    ma = close.rolling(n_ma).mean()
    ret = close.pct_change()
    sigma = ret.rolling(n_ma).std()

    dist = close - ma
    dist_norm = dist / (ma * sigma)

    tend_ma = close.rolling(n_tend).mean()
    tend_ref = tend_ma.shift(n_tend)
    tend_up = tend_ma > tend_ref

    hora = df.index.hour
    ini = hora_ini % 24
    fin = (hora_ini + ancho) % 24
    if ini < fin:
        en_ventana = (hora >= ini) & (hora < fin)
    else:
        en_ventana = (hora >= ini) | (hora < fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - close.shift(1)).abs()
    low_close = (df["low"] - close.shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma"] = sigma
    out["dist_norm"] = dist_norm
    out["tend_ma"] = tend_ma
    out["tend_ref"] = tend_ref
    out["tend_up"] = tend_up.astype(float)
    out["en_ventana"] = en_ventana.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, hora_ini, ancho, n_ma, k_sigma, n_tend):
    ind = indicators(df, hora_ini, ancho, n_ma, k_sigma, n_tend)
    close = df["close"]

    cond_ventana = ind["en_ventana"] > 0.5
    cond_desvio = ind["dist_norm"] <= -k_sigma
    cond_tend = ind["tend_up"] > 0.5

    entries = cond_ventana & cond_desvio & cond_tend
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    n_atr = n_ma
    stop_atr = 1.5
    hold_max = 24

    in_pos = False
    entry_price = np.nan
    bars_in_pos = 0

    close_vals = close.values
    ma_vals = ind["ma"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            c = close_vals[i]
            ma_i = ma_vals[i]
            atr_i = atr_vals[i]

            hit_target = (not np.isnan(ma_i)) and (c >= ma_i)
            hit_stop = (not np.isnan(atr_i)) and (c <= entry_price - stop_atr * atr_i)
            hit_time = bars_in_pos >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_vals[i] = True
                in_pos = False
                entry_price = np.nan
                bars_in_pos = 0
        else:
            if entries_vals[i]:
                in_pos = True
                entry_price = close_vals[i]
                bars_in_pos = 0

    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits