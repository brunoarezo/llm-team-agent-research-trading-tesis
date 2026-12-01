import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (8, 20, "int"),
    "atr_n": (24, 48, "int"),
    "z_entry": (1.0, 2.0, "float"),
    "trend_n": (120, 250, "int"),
    "max_hold": (8, 20, "int"),
}


def indicators(df, sma_n, atr_n, z_entry, trend_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    z = (close - sma) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    out["z"] = z
    return out


def generate_signals(df, sma_n, atr_n, z_entry, trend_n, max_hold):
    z_exit = 0.0

    ind = indicators(df, sma_n, atr_n, z_entry, trend_n, max_hold)
    z = ind["z"]
    trend_sma = ind["trend_sma"]
    close = df["close"]

    entry_cond = (z < -z_entry) & (close > trend_sma) & z.notna() & trend_sma.notna()
    exit_cond_signal = z > -z_exit

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.values
    exit_sig_vals = exit_cond_signal.values
    z_vals = z.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            should_exit = False
            if not np.isnan(z_vals[i]) and exit_sig_vals[i]:
                should_exit = True
            elif bars_held >= max_hold:
                should_exit = True

            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits