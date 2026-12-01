import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_atr": (1.2, 3.0, "float"),
    "close_pos": (0.20, 0.45, "float"),
    "hold_bars": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, k_atr, close_pos, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    bar_range = df["high"] - df["low"]
    bar_range_safe = bar_range.replace(0, np.nan)

    close_in_range = (df["close"] - df["low"]) / bar_range_safe

    is_bearish = df["close"] < df["open"]
    is_shock = tr > (k_atr * atr)
    is_lower_third = close_in_range <= close_pos

    shock_signal = is_shock & is_bearish & is_lower_third

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["close_in_range"] = close_in_range
    out["is_shock_bar"] = shock_signal.astype(float)
    out["shock_bar_low"] = df["low"].where(shock_signal)
    out["shock_bar_high"] = df["high"].where(shock_signal)

    return out


def generate_signals(df, n_atr, k_atr, close_pos, hold_bars):
    ind = indicators(df, n_atr, k_atr, close_pos, hold_bars)

    shock = ind["is_shock_bar"] > 0.5
    shock_low = ind["shock_bar_low"].shift(1)
    shock_high = ind["shock_bar_high"].shift(1)
    was_shock_prev = shock.shift(1).fillna(False)

    no_new_low = df["low"] >= shock_low

    entries = (was_shock_prev & no_new_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    shock_high_vals = shock_high.to_numpy()

    for i in entry_idx:
        target_exit = min(i + hold_bars, n - 1)
        early_exit = None
        level = shock_high_vals[i]
        if not np.isnan(level):
            for j in range(i + 1, target_exit + 1):
                if high_vals[j] > level:
                    early_exit = j
                    break
        exit_pos = early_exit if early_exit is not None else target_exit
        exits.iloc[exit_pos] = True

    return entries, exits