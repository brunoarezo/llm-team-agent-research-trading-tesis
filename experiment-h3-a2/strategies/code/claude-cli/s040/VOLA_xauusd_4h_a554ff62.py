import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "k_exp": (1.3, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
    "min_close_pos": (0.35, 0.65, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_vol, k_exp, hold_bars, min_close_pos):
    true_range = _true_range(df)
    avg_range = true_range.rolling(window=n_vol, min_periods=n_vol).mean()

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng
    close_pos = close_pos.fillna(0.5)

    is_shock = true_range > (k_exp * avg_range)
    shock_high_close = is_shock & (close_pos > min_close_pos)

    tr_prev = true_range.shift(1)
    avg_range_prev = avg_range.shift(1)
    shock_prev = shock_high_close.shift(1).fillna(False).astype(bool)
    high_prev = df["high"].shift(1)

    is_contraction = true_range < tr_prev
    below_shock_high = df["close"] < high_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["avg_range"] = avg_range
    out["close_pos"] = close_pos
    out["is_shock"] = is_shock.astype(float)
    out["shock_high_close"] = shock_high_close.astype(float)
    out["shock_prev"] = shock_prev.astype(float)
    out["is_contraction"] = is_contraction.astype(float)
    out["below_shock_high"] = below_shock_high.astype(float)
    out["shock_high_ref"] = high_prev
    out["reexpansion_level"] = k_exp * avg_range_prev

    return out


def generate_signals(df, n_vol, k_exp, hold_bars, min_close_pos):
    ind = indicators(df, n_vol, k_exp, hold_bars, min_close_pos)

    shock_prev = ind["shock_prev"].fillna(0).astype(bool)
    is_contraction = ind["is_contraction"].fillna(0).astype(bool)
    below_shock_high = ind["below_shock_high"].fillna(0).astype(bool)

    entries = shock_prev & is_contraction & below_shock_high
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    true_range = ind["true_range"]
    reexpansion_level = ind["reexpansion_level"]
    shock_high_ref = ind["shock_high_ref"]

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        shock_high = shock_high_ref.iloc[pos]
        deadline = min(pos + hold_bars, n - 1)

        exit_pos = deadline

        for j in range(pos + 1, deadline + 1):
            broke_high = df["close"].iloc[j] > shock_high
            re_expanded = (
                pd.notna(reexpansion_level.iloc[j])
                and true_range.iloc[j] > reexpansion_level.iloc[j]
            )
            if broke_high or re_expanded:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits