import pandas as pd
import numpy as np

PARAM_SPACE = {
    "theta": (1.3, 2.2, "float"),
    "f": (0.3, 0.5, "float"),
}

HOLD_BARS = 6
ATR_WINDOW = 120


def indicators(df, theta, f):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    true_range = high - low

    atr_fijo = true_range.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_fijo"] = atr_fijo
    out["close_pos"] = close_pos
    out["expansion_ratio"] = true_range / atr_fijo
    return out


def generate_signals(df, theta, f):
    ind = indicators(df, theta, f)

    hour = df.index.hour
    operable = hour != 0

    expansion_ok = ind["expansion_ratio"] >= theta
    close_low_ok = ind["close_pos"] <= f

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    n = len(df)
    idx = df.index

    for i in range(n):
        if not in_position:
            if (
                operable[i]
                and bool(expansion_ok.iloc[i])
                and bool(close_low_ok.iloc[i])
                and not pd.isna(ind["atr_fijo"].iloc[i])
                and not pd.isna(ind["close_pos"].iloc[i])
            ):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = df["high"].iloc[i]
        else:
            bars_since_entry = i - entry_idx
            target_hit = df["close"].iloc[i] > entry_high
            time_hit = bars_since_entry >= HOLD_BARS

            if (target_hit or time_hit) and operable[i]:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
            elif target_hit or time_hit:
                # Exit condition met on a non-operable (00:00) bar:
                # defer to the next operable bar's close.
                j = i + 1
                while j < n and not operable[j]:
                    j += 1
                if j < n:
                    exits.iloc[j] = True
                    in_position = False
                    entry_idx = -1
                    entry_high = np.nan
                else:
                    # No future operable bar available; force close at last bar.
                    exits.iloc[n - 1] = True
                    in_position = False
                    entry_idx = -1
                    entry_high = np.nan
                # Skip ahead so we don't re-evaluate already-handled bars.
                # (loop continues naturally; in_position now False)

    return entries, exits