import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_len": (30, 220, "int"),
    "ma_len": (20, 150, "int"),
    "atr_mult_trail": (1.5, 5.0, "float"),
    "atr_len": (7, 30, "int"),
}


def indicators(df, mom_len, ma_len, atr_mult_trail, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    momentum = close - close.shift(mom_len)

    ema = close.ewm(span=ma_len, adjust=False).mean()
    ema_slope = ema - ema.shift(10)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_len, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["ema"] = ema
    out["ema_slope"] = ema_slope
    out["atr"] = atr
    return out


def generate_signals(df, mom_len, ma_len, atr_mult_trail, atr_len):
    close = df["close"]
    ind = indicators(df, mom_len, ma_len, atr_mult_trail, atr_len)

    momentum_pos = ind["momentum"] > 0
    above_ema = close > ind["ema"]
    slope_pos = ind["ema_slope"] > 0

    raw_signal = momentum_pos & above_ema & slope_pos
    signal_prev_bar = raw_signal.shift(1).fillna(False)

    momentum_reversed = ind["momentum"] < 0

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = -np.inf

    close_vals = close.values
    atr_vals = ind["atr"].values
    signal_vals = signal_prev_bar.values
    mom_rev_vals = momentum_reversed.values

    for i in range(n):
        if in_position:
            running_max_close = max(running_max_close, close_vals[i])
            atr_val = atr_vals[i]
            trail_stop = running_max_close - atr_mult_trail * atr_val if not np.isnan(atr_val) else -np.inf
            exit_trail = close_vals[i] < trail_stop
            exit_rev = bool(mom_rev_vals[i]) if not pd.isna(mom_rev_vals[i]) else False

            if exit_trail or exit_rev:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf
        else:
            if bool(signal_vals[i]) if not pd.isna(signal_vals[i]) else False:
                entries.iloc[i] = True
                in_position = True
                running_max_close = close_vals[i]

    return entries, exits