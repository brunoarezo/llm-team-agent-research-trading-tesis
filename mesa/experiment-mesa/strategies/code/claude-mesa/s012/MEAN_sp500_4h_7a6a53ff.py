import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_vwap": (6, 200, "int"),
    "k_dev": (1.0, 3.0, "float"),
}


def indicators(df, w_vwap, k_dev):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(window=w_vwap, min_periods=w_vwap).sum()
    sum_vol = volume.rolling(window=w_vwap, min_periods=w_vwap).sum()
    vwap = sum_pv / sum_vol

    dev = (close - vwap) / vwap
    s = dev.rolling(window=w_vwap, min_periods=w_vwap).std()

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["dev"] = dev
    out["s"] = s
    out["threshold"] = -k_dev * s
    return out


def generate_signals(df, w_vwap, k_dev):
    ind = indicators(df, w_vwap, k_dev)
    close = df["close"]
    vwap = ind["vwap"]
    dev = ind["dev"]
    s = ind["s"]

    warmup = 2 * w_vwap
    n = len(df)

    is_tradable = df.index.hour != 0

    entry_cond = (dev <= -k_dev * s) & is_tradable
    entry_cond = entry_cond.fillna(False)

    exit_signal_raw = (close >= vwap).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    bars_in_position = 0

    entry_valid_idx = np.zeros(n, dtype=bool)
    entry_valid_idx[warmup:] = True

    for i in range(n):
        if not entry_valid_idx[i]:
            continue

        if position_open:
            bars_in_position += 1
            tradable = is_tradable[i]
            bench_hit = exit_signal_raw.iloc[i]
            time_hit = bars_in_position >= 12

            if (bench_hit or time_hit) and tradable:
                exits.iloc[i] = True
                position_open = False
                bars_in_position = 0
            # si no es tradable (00:00), se posterga a la siguiente barra operable
            continue

        if entry_cond.iloc[i]:
            entries.iloc[i] = True
            position_open = True
            bars_in_position = 0

    return entries, exits