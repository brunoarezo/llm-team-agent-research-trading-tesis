import pandas as pd
import numpy as np

PARAM_SPACE = {
    "seq_n": (2, 6, "int"),
    "k_comp": (0.4, 1.2, "float"),
    "atr_n": (7, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, seq_n, k_comp, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma = close.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low

    down_bar = close < prev_close
    # cuenta de barras bajistas consecutivas (incluyendo la actual)
    down_streak = down_bar.astype(int).groupby(
        (~down_bar).cumsum()
    ).cumsum()
    down_streak = down_streak.where(down_bar, 0)

    seq_ok = down_streak >= seq_n
    comp_ok = bar_range < (k_comp * atr)
    below_sma = close < sma

    # máximo de las últimas seq_n barras (incluida la actual), para la salida
    seq_high = high.rolling(seq_n, min_periods=seq_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["bar_range"] = bar_range
    out["down_streak"] = down_streak.astype(float)
    out["seq_ok"] = seq_ok.astype(float)
    out["comp_ok"] = comp_ok.astype(float)
    out["below_sma"] = below_sma.astype(float)
    out["seq_high"] = seq_high
    return out


def generate_signals(df, seq_n, k_comp, atr_n, hold_max):
    ind = indicators(df, seq_n, k_comp, atr_n, hold_max)
    close = df["close"]

    entry_cond = (
        (ind["seq_ok"] > 0)
        & (ind["comp_ok"] > 0)
        & (ind["below_sma"] > 0)
        & ind["atr"].notna()
        & ind["sma"].notna()
        & ind["seq_high"].notna()
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    seq_high_at_entry = np.nan

    entries_arr = entries.to_numpy()
    seq_high_arr = ind["seq_high"].to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            exit_now = False
            if close_arr[i] > seq_high_at_entry:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                seq_high_at_entry = np.nan
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            seq_high_at_entry = seq_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits