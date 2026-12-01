import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_up": (20, 120, "int"),
    "n_dn": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "vol_min": (0.8, 1.8, "float"),
    "k_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_up, n_dn, atr_n, vol_min, k_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_baseline = atr.rolling(atr_n * 3).mean()

    donchian_up = high.shift(1).rolling(n_up).max()
    donchian_dn = low.shift(1).rolling(n_dn).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_baseline"] = atr_baseline
    out["donchian_up"] = donchian_up
    out["donchian_dn"] = donchian_dn
    out["vol_filter"] = atr > (atr_baseline * vol_min)
    return out


def generate_signals(df, n_up, n_dn, atr_n, vol_min, k_atr):
    ind = indicators(df, n_up, n_dn, atr_n, vol_min, k_atr)
    close = df["close"]

    breakout_up = close > ind["donchian_up"]
    vol_ok = ind["vol_filter"]

    entries = (breakout_up & vol_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    close_vals = close.values
    dn_vals = ind["donchian_dn"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            dn = dn_vals[i]
            atr_i = atr_vals[i]
            channel_exit = (not np.isnan(dn)) and (close_vals[i] < dn)
            trail_exit = (not np.isnan(atr_i)) and (
                close_vals[i] < running_max - k_atr * atr_i
            )

            if channel_exit or trail_exit:
                exits.iloc[i] = True
                in_position = False
                running_max = -np.inf
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            running_max = close_vals[i]

    return entries, exits