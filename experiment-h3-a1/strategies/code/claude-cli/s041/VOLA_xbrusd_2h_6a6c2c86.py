import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_mult": (1.2, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "n_ma": (10, 60, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_mult, n_atr, n_ma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_avg = tr.rolling(n_atr).mean().shift(1)
    sma = close.rolling(n_ma).mean()

    shock_tr = tr.shift(1)
    shock_atr_ref = atr_avg.shift(1)
    shock_bearish = (close.shift(1) < open_.shift(1)).astype(float)
    reabsorption_low = low - low.shift(1)
    reabsorption_close = close - close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_avg"] = atr_avg
    out["sma"] = sma
    out["shock_tr"] = shock_tr
    out["shock_atr_ref"] = shock_atr_ref
    out["shock_bearish"] = shock_bearish
    out["reabsorption_low"] = reabsorption_low
    out["reabsorption_close"] = reabsorption_close
    return out


def generate_signals(df, atr_mult, n_atr, n_ma, hold_bars):
    ind = indicators(df, atr_mult, n_atr, n_ma, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    shock_condition = (ind["shock_tr"] > atr_mult * ind["shock_atr_ref"]) & (
        ind["shock_bearish"] > 0.5
    )
    reabsorption_condition = (low > prev_low) & (close > prev_close)
    below_ma = close < ind["sma"]

    entry_signal = (shock_condition & reabsorption_condition & below_ma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    prev_high_vals = prev_high.values
    prev_low_vals = prev_low.values
    entry_signal_vals = entry_signal.values

    in_position = False
    bars_held = 0
    shock_high_val = np.nan
    shock_low_val = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                shock_high_val = prev_high_vals[i]
                shock_low_val = prev_low_vals[i]
        else:
            bars_held += 1
            c = close_vals[i]
            exit_cond = (
                (c > shock_high_val)
                or (c < shock_low_val)
                or (bars_held >= hold_bars)
            )
            if exit_cond:
                exits.iloc[i] = True
                in_position = False

    return entries, exits