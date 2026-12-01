import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_len": (20, 100, "int"),
    "atr_len": (10, 60, "int"),
    "entry_k": (0.5, 2.5, "float"),
    "exit_k": (-1.0, 1.0, "float"),
    "max_hold": (20, 200, "int"),
}


def indicators(df, sma_len, atr_len, entry_k, exit_k, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    z = (close - sma) / atr.replace(0.0, np.nan)
    sma_slope = sma - sma.shift(5)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "z": z,
            "sma_slope": sma_slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_len, atr_len, entry_k, exit_k, max_hold):
    ind = indicators(df, sma_len, atr_len, entry_k, exit_k, max_hold)
    z = ind["z"]
    sma_rising = ind["sma_slope"] > 0

    entry_cond = (z >= entry_k) & sma_rising
    exit_cond_signal = z < exit_k

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = entry_cond.to_numpy()
    exit_sig_vals = exit_cond_signal.to_numpy()
    valid_vals = z.notna().to_numpy()

    for i in range(n):
        if not in_position:
            if valid_vals[i] and entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (valid_vals[i] and exit_sig_vals[i]) or (bars_in_pos >= max_hold)
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits