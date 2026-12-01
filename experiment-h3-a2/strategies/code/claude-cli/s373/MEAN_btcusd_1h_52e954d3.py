import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "z_purga": (1.5, 4.0, "float"),
    "sma_n": (100, 300, "int"),
    "target_atr": (1.0, 5.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, vol_n, z_purga, sma_n, target_atr, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = np.log(close / close.shift(1))
    sigma = ret.rolling(vol_n).std()
    z = ret / sigma

    sma = close.rolling(sma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["z"] = z
    out["sma"] = sma
    out["atr"] = atr
    out["estructura_intacta"] = close > sma
    out["purga_extrema"] = z < -z_purga
    return out


def generate_signals(df, vol_n, z_purga, sma_n, target_atr, stop_atr):
    hold_max = 12

    ind = indicators(df, vol_n, z_purga, sma_n, target_atr, stop_atr)

    close = df["close"]
    atr = ind["atr"]

    setup = (ind["purga_extrema"] & ind["estructura_intacta"]).shift(1).fillna(False)

    entries = setup & atr.shift(1).notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    final_entries = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                prev_atr = atr.iloc[i - 1] if i > 0 else np.nan
                if pd.notna(prev_atr) and prev_atr > 0:
                    in_position = True
                    entry_price = close_arr[i]
                    entry_atr = prev_atr
                    bars_in_trade = 0
                    final_entries[i] = True
        else:
            bars_in_trade += 1
            target_price = entry_price + target_atr * entry_atr
            stop_price = entry_price - stop_atr * entry_atr

            hit_target = high_arr[i] >= target_price
            hit_stop = low_arr[i] <= stop_price
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    entries_final = pd.Series(final_entries, index=df.index)
    exits_final = pd.Series(exits_arr, index=df.index)

    return entries_final, exits_final