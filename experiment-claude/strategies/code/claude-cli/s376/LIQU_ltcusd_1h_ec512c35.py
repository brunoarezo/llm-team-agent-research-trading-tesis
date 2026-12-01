import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_len": (20, 150, "int"),
    "vol_pct": (5.0, 40.0, "float"),
    "ret_bars": (2, 12, "int"),
    "ret_k": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, look_len, vol_pct, ret_bars, ret_k, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_rank_pct = volume.rolling(look_len).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    ret_1bar = close.pct_change()
    roll_std = ret_1bar.rolling(look_len).std()

    cum_ret = close.pct_change(ret_bars)

    threshold = -ret_k * roll_std

    out = pd.DataFrame(index=df.index)
    out["vol_rank_pct"] = vol_rank_pct
    out["roll_std"] = roll_std
    out["cum_ret"] = cum_ret
    out["threshold"] = threshold
    return out


def generate_signals(df, look_len, vol_pct, ret_bars, ret_k, hold_max):
    close = df["close"]
    ind = indicators(df, look_len, vol_pct, ret_bars, ret_k, hold_max)

    cond_vol = ind["vol_rank_pct"] < vol_pct
    cond_ret = ind["cum_ret"] < ind["threshold"]

    entries_raw = (cond_vol & cond_ret).fillna(False)

    # referencia de techo: máximo de cierres de las ret_bars barras previas a la entrada
    prior_max_close = close.shift(1).rolling(ret_bars).max()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    exit_level = np.nan

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    prior_max_arr = prior_max_close.to_numpy()

    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entries_arr[i] and not np.isnan(prior_max_arr[i]):
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
                exit_level = prior_max_arr[i]
        else:
            bars_in_trade += 1
            hit_target = close_arr[i] > exit_level
            hit_time = bars_in_trade >= hold_max
            if hit_target or hit_time:
                exits_out[i] = True
                in_position = False
                exit_level = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits