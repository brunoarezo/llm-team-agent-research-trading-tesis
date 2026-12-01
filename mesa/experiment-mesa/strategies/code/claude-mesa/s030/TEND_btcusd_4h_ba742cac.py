import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 20, "int"),
    "n_slow": (100, 220, "int"),
    "d": (0.1, 0.6, "float"),
    "t": (0.75, 2.5, "float"),
}


def indicators(df, n_fast, n_slow, d, t):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(n_fast, min_periods=n_fast).mean()
    sma_slow = close.rolling(n_slow, min_periods=n_slow).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    band_low = sma_fast - d * atr
    band_high = sma_fast + d * atr

    is_midnight = df.index.hour == 0

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["band_low"] = band_low
    out["band_high"] = band_high
    out["trend_up"] = (close > sma_slow) & (sma_fast > sma_slow)
    out["in_band"] = (close >= band_low) & (close <= band_high)
    out["is_midnight"] = is_midnight
    return out


def generate_signals(df, n_fast, n_slow, d, t):
    close = df["close"]
    ind = indicators(df, n_fast, n_slow, d, t)

    sma_slow = ind["sma_slow"]
    atr = ind["atr"]
    trend_up = ind["trend_up"]
    in_band = ind["in_band"]
    is_midnight = ind["is_midnight"]

    entry_cond = trend_up & in_band & (~is_midnight)
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_idx = -1
    running_max_close = -np.inf
    bars_held = 0

    close_vals = close.values
    sma_slow_vals = sma_slow.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values
    is_midnight_vals = is_midnight.values

    pending_exit = False

    for i in range(n):
        c = close_vals[i]

        if position_open:
            bars_held += 1
            if c > running_max_close:
                running_max_close = c

            exit_trigger = False

            if not np.isnan(atr_vals[i]) and c < (running_max_close - t * atr_vals[i]):
                exit_trigger = True

            if not exit_trigger and not np.isnan(sma_slow_vals[i]) and c < sma_slow_vals[i]:
                exit_trigger = True

            if not exit_trigger and bars_held >= 60:
                exit_trigger = True

            if exit_trigger or pending_exit:
                if is_midnight_vals[i]:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    position_open = False
                    pending_exit = False
                    running_max_close = -np.inf
                    bars_held = 0
                    continue

        if not position_open and entry_cond_vals[i]:
            entries.iloc[i] = True
            position_open = True
            running_max_close = c
            bars_held = 0
            pending_exit = False

    return entries, exits