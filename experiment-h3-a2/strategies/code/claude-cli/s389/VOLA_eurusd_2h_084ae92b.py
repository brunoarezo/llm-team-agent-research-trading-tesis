import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_len": (10, 40, "int"),
    "range_mult": (1.3, 2.5, "float"),
    "reabs_frac": (0.3, 0.7, "float"),
    "ma_len": (10, 50, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, range_len, range_mult, reabs_frac, ma_len, hold_bars):
    rng = df["high"] - df["low"]
    avg_rng = rng.rolling(range_len).mean().shift(1)
    rng_ratio = rng / avg_rng

    reabs_level = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    ma = df["close"].rolling(ma_len).mean()

    is_expansion = rng > (range_mult * avg_rng)
    is_bearish = df["close"] < df["open"]
    is_reabsorbed = reabs_level > reabs_frac
    below_ma = df["close"] < ma

    invalidation_level = df["low"] - 0.5 * rng

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["range_ratio"] = rng_ratio
    out["reabs_level"] = reabs_level
    out["ma"] = ma
    out["is_expansion"] = is_expansion
    out["is_bearish"] = is_bearish
    out["is_reabsorbed"] = is_reabsorbed
    out["below_ma"] = below_ma
    out["invalidation_level"] = invalidation_level

    return out


def generate_signals(df, range_len, range_mult, reabs_frac, ma_len, hold_bars):
    ind = indicators(df, range_len, range_mult, reabs_frac, ma_len, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_bar = (
        ind["is_expansion"]
        & ind["is_bearish"]
        & ind["is_reabsorbed"]
        & ind["below_ma"]
    ).fillna(False)

    close = df["close"].values
    ma_vals = ind["ma"].values
    invalid_vals = ind["invalidation_level"].values
    signal_vals = signal_bar.values

    in_position = False
    entry_idx = -1
    i = 0
    while i < n - 1:
        if not in_position and signal_vals[i]:
            # entry at open of next bar
            entries.iloc[i + 1] = True
            in_position = True
            entry_idx = i + 1
            invalid_level_for_trade = invalid_vals[i]
            i += 1
            continue

        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(ma_vals[i]) and close[i] >= ma_vals[i]:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(invalid_level_for_trade) and close[i] < invalid_level_for_trade:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

        i += 1

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits