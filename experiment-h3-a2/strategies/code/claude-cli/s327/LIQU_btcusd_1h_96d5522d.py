import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "mult_vol": (1.2, 4.0, "float"),
    "pct_rango": (0.10, 0.50, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_vol, mult_vol, pct_rango, hold_max):
    volume = df["volume"]
    vol_media = volume.rolling(window=n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_media

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango

    retorno = df["close"] / df["open"] - 1.0

    out = pd.DataFrame(index=df.index)
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["pos_cierre"] = pos_cierre
    out["retorno"] = retorno
    return out


def generate_signals(df, n_vol, mult_vol, pct_rango, hold_max):
    ind = indicators(df, n_vol, mult_vol, pct_rango, hold_max)

    cond_vol = ind["vol_ratio"] > mult_vol
    cond_pos = ind["pos_cierre"] <= pct_rango
    cond_ret = ind["retorno"] < 0.0

    entries = (cond_vol & cond_pos & cond_ret).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"].values
    close = df["close"].values
    entries_arr = entries.values

    in_pos = False
    entry_high = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if close[i] > entry_high or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_pos = False

        if not in_pos and entries_arr[i]:
            in_pos = True
            entry_high = high[i]
            bars_in_pos = 0

    return entries, exits