import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "exp_mult": (1.3, 3.0, "float"),
    "recogida_min": (0.4, 0.8, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, rango_n, exp_mult, recogida_min, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_medio = rango.rolling(rango_n).mean().shift(1)
    rango_ratio = rango / rango_medio

    denom = rango.replace(0.0, np.nan)
    recogida = (close - low) / denom

    retorno_barra = (close - open_) / open_.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["rango_ratio"] = rango_ratio
    out["recogida"] = recogida
    out["retorno_barra"] = retorno_barra
    return out


def generate_signals(df, rango_n, exp_mult, recogida_min, hold_bars):
    ind = indicators(df, rango_n, exp_mult, recogida_min, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    expansion = ind["rango_ratio"] >= exp_mult
    recogida_ok = ind["recogida"] >= recogida_min
    barra_caida = ind["retorno_barra"] < 0.0

    entries = (expansion & recogida_ok & barra_caida).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        sig_high = high_arr[i]
        sig_low = low_arr[i]
        exit_pos = None
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            c = close_arr[j]
            if c > sig_high or c < sig_low:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    return entries, exits