import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_comp": (3, 20, "int"),
    "pct_low": (5.0, 40.0, "float"),
    "hold_bars": (2, 20, "int"),
    "mult_exit": (1.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, n_comp, pct_low, hold_bars, mult_exit):
    n_atr = int(n_atr)
    n_comp = int(n_comp)
    hold_bars = int(hold_bars)

    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    comp_avg = atr.rolling(n_comp, min_periods=n_comp).mean()

    rank_window = 250
    min_p = max(20, n_comp)
    pct_rank = comp_avg.rolling(rank_window, min_periods=min_p).apply(
        lambda x: (x[:-1] < x[-1]).mean() * 100.0, raw=True
    )

    close_shift = df["close"].shift(n_comp)
    no_breakdown = df["close"] > close_shift

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["comp_avg"] = comp_avg
    out["pct_rank"] = pct_rank
    out["close_shift_ncomp"] = close_shift
    out["no_breakdown"] = no_breakdown.astype(float)
    out["expansion_threshold"] = mult_exit * atr

    return out


def generate_signals(df, n_atr, n_comp, pct_low, hold_bars, mult_exit):
    n_atr = int(n_atr)
    n_comp = int(n_comp)
    hold_bars = int(hold_bars)

    ind = indicators(df, n_atr, n_comp, pct_low, hold_bars, mult_exit)

    compressed = ind["pct_rank"] < pct_low
    no_breakdown = ind["no_breakdown"] > 0.5

    entries_raw = compressed & no_breakdown & ind["pct_rank"].notna() & ind["comp_avg"].notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    tr_vals = ind["true_range"].values
    atr_vals = ind["atr"].values
    entry_flags = entries_raw.values

    in_position = False
    bars_in_pos = 0

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            expansion_exit = (
                not np.isnan(atr_vals[i])
                and not np.isnan(tr_vals[i])
                and tr_vals[i] > mult_exit * atr_vals[i]
            )
            time_exit = bars_in_pos >= hold_bars
            if expansion_exit or time_exit:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entry_flags[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits