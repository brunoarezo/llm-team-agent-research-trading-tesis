import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "n_banda": (15, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "n_seq": (3, 10, "int"),
    "seq_min": (2, 8, "int"),
}


def indicators(df, n_vol, n_banda, k_banda, n_seq, seq_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(n_vol, min_periods=n_vol).std()
    media = close.rolling(n_banda, min_periods=n_banda).mean()

    dev = (close - media) / (sigma * close)

    down_close = (close < close.shift(1)).astype(float)
    seq_count = down_close.rolling(n_seq, min_periods=n_seq).sum()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["media"] = media
    out["dev"] = dev
    out["seq_count"] = seq_count
    out["close_pos"] = close_pos

    return out


def generate_signals(df, n_vol, n_banda, k_banda, n_seq, seq_min):
    close = df["close"]
    ind = indicators(df, n_vol, n_banda, k_banda, n_seq, seq_min)

    dev = ind["dev"]
    seq_count = ind["seq_count"]
    close_pos = ind["close_pos"]
    media = ind["media"]

    k_salida = k_banda * 0.4
    hold_max = n_banda

    cond_banda = dev < -k_banda
    cond_seq = seq_count >= seq_min
    cond_pos = close_pos > 0.5

    entries = (cond_banda & cond_seq & cond_pos).fillna(False)

    exit_recup = dev > -k_salida
    exit_media = close > media
    exit_cond = (exit_recup | exit_media).fillna(False)

    entries_arr = entries.to_numpy()
    exit_arr = exit_cond.to_numpy()
    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits