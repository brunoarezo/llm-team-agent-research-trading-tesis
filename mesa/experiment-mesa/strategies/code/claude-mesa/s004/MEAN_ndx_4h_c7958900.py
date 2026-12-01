import pandas as pd
import numpy as np

PARAM_SPACE = {
    "window": (6, 25, "int"),
    "shock_atr": (0.8, 2.5, "float"),
    "conc": (0.4, 0.85, "float"),
    "hold_max": (2, 12, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, window, shock_atr, conc, hold_max):
    close = df["close"]

    atr14 = _atr(df, 14).shift(1)
    atr_frac = atr14 / close.shift(1)

    bar_ret = close / close.shift(1) - 1.0
    window_ret = close / close.shift(window) - 1.0

    bar_drop = close.shift(1) - close
    window_drop = close.shift(window) - close
    conc_ratio = bar_drop / window_drop.replace(0, np.nan)

    shock_threshold = -shock_atr * atr_frac

    out = pd.DataFrame(index=df.index)
    out["atr_frac"] = atr_frac
    out["bar_ret"] = bar_ret
    out["window_ret"] = window_ret
    out["conc_ratio"] = conc_ratio
    out["shock_threshold"] = shock_threshold
    out["shock_open"] = df["open"]
    return out


def generate_signals(df, window, shock_atr, conc, hold_max):
    ind = indicators(df, window, shock_atr, conc, hold_max)
    close = df["close"]
    n = len(df)

    not_midnight = df.index.hour != 0

    is_shock = (
        (ind["bar_ret"] <= ind["shock_threshold"])
        & (ind["window_ret"] < 0)
        & (ind["conc_ratio"] >= conc)
        & not_midnight
        & ind["bar_ret"].notna()
        & ind["window_ret"].notna()
        & ind["conc_ratio"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    shock_open_price = None
    entry_idx = None

    close_vals = close.values
    open_vals = df["open"].values
    is_shock_vals = is_shock.values
    hour_vals = df.index.hour.values

    for i in range(n):
        if not in_position:
            if is_shock_vals[i]:
                entries.iloc[i] = True
                in_position = True
                shock_open_price = open_vals[i]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            target_hit = close_vals[i] >= shock_open_price
            time_up = bars_held >= hold_max

            should_close = target_hit or time_up
            if should_close:
                if hour_vals[i] == 0:
                    # defer to next bar's close
                    continue
                exits.iloc[i] = True
                in_position = False
                shock_open_price = None
                entry_idx = None

    return entries, exits