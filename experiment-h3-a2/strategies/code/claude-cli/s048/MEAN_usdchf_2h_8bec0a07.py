import numpy as np
import pandas as pd

PARAM_SPACE = {
    "media_n": (10, 60, "int"),
    "k_sd": (1.0, 3.0, "float"),
    "n_seq": (2, 10, "int"),
    "r_max": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, media_n, k_sd, n_seq, r_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    media = close.rolling(media_n).mean()
    sd_ret = ret.rolling(media_n).std()
    lower_band = media - k_sd * sd_ret * close

    seq_ret = close.pct_change(n_seq)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()
    tr_ratio = tr / atr20

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["sd_ret"] = sd_ret
    out["lower_band"] = lower_band
    out["seq_ret"] = seq_ret
    out["tr"] = tr
    out["atr20"] = atr20
    out["tr_ratio"] = tr_ratio
    out["close"] = close
    return out


def generate_signals(df, media_n, k_sd, n_seq, r_max, hold_max):
    ind = indicators(df, media_n, k_sd, n_seq, r_max, hold_max)

    close = df["close"]

    below_band = close < ind["lower_band"]
    seq_neg = ind["seq_ret"] < 0
    no_expansion = ind["tr_ratio"] <= r_max

    valid = ind["media"].notna() & ind["sd_ret"].notna() & ind["seq_ret"].notna() & ind["atr20"].notna()

    raw_entry = below_band & seq_neg & no_expansion & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    media_arr = ind["media"].to_numpy()
    close_arr = close.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            above_media = (not np.isnan(media_arr[i])) and (close_arr[i] > media_arr[i])
            timed_out = bars_in_pos >= hold_max
            if above_media or timed_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits