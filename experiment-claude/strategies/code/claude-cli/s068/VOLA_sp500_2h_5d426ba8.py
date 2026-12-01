import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (3, 12, "int"),
    "n_slow": (15, 60, "int"),
    "exp_ratio": (1.05, 2.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_fast, n_slow, exp_ratio, hold_bars):
    tr = _true_range(df)

    atr_fast = tr.rolling(n_fast).mean()
    atr_slow = tr.rolling(n_slow).mean()

    expansion_ratio = atr_fast / atr_slow

    sma_slow = df["close"].rolling(n_slow).mean()

    cum_return_fast = df["close"] / df["close"].shift(n_fast) - 1.0

    is_expansion = expansion_ratio > exp_ratio
    expansion_streak = is_expansion.astype(int).groupby(
        (~is_expansion).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["expansion_ratio"] = expansion_ratio
    out["expansion_streak"] = expansion_streak
    out["sma_slow"] = sma_slow
    out["cum_return_fast"] = cum_return_fast
    return out


def generate_signals(df, n_fast, n_slow, exp_ratio, hold_bars):
    ind = indicators(df, n_fast, n_slow, exp_ratio, hold_bars)

    condition = (
        (ind["expansion_streak"] >= 2)
        & (ind["cum_return_fast"] < 0)
        & (df["close"] < ind["sma_slow"])
    )

    valid = ind["atr_slow"].notna() & ind["sma_slow"].notna() & ind["cum_return_fast"].notna()
    entries = (condition & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    sma_vals = ind["sma_slow"].to_numpy()

    for i in entry_idx:
        time_exit = i + hold_bars
        exit_pos = min(time_exit, n - 1)

        mean_revert_pos = None
        for j in range(i + 1, min(time_exit, n - 1) + 1):
            if not np.isnan(sma_vals[j]) and close_vals[j] > sma_vals[j]:
                mean_revert_pos = j
                break

        if mean_revert_pos is not None:
            exit_pos = mean_revert_pos

        exits.iloc[exit_pos] = True

    return entries, exits