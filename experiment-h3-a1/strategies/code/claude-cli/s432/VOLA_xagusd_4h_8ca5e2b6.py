import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_len": (10, 30, "int"),
    "rank_len": (250, 1000, "int"),
    "rv_pct": (0.8, 0.95, "float"),
    "contract_bars": (1, 3, "int"),
    "max_hold": (6, 24, "int"),
}


def indicators(df, rv_len, rank_len, rv_pct, contract_bars, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(rv_len).std()

    rv_rank_threshold = rv.rolling(rank_len, min_periods=max(2, rank_len // 5)).quantile(rv_pct)

    spike = (rv > rv_rank_threshold).astype(float)

    spike_recent = spike.rolling(5, min_periods=1).max()

    rv_diff = rv.diff()
    contracting_flag = (rv_diff < 0).astype(float)
    contracting_count = contracting_flag.rolling(contract_bars, min_periods=contract_bars).sum()
    is_contracting = (contracting_count >= contract_bars).astype(float)

    prev3_low_min = df["low"].shift(1).rolling(3, min_periods=3).min()
    close_above_prev_low = (close > prev3_low_min).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_rank_threshold"] = rv_rank_threshold
    out["spike"] = spike
    out["spike_recent"] = spike_recent
    out["is_contracting"] = is_contracting
    out["close_above_prev_low"] = close_above_prev_low
    return out


def generate_signals(df, rv_len, rank_len, rv_pct, contract_bars, max_hold):
    ind = indicators(df, rv_len, rank_len, rv_pct, contract_bars, max_hold)

    entries = (
        (ind["spike_recent"] >= 1.0)
        & (ind["is_contracting"] >= 1.0)
        & (ind["close_above_prev_low"] >= 1.0)
    ).fillna(False)

    new_spike_exit = (ind["spike"] >= 1.0).fillna(False)

    exits = pd.Series(False, index=df.index)
    hold_counter = 0
    in_position = False

    entries_arr = entries.values
    exit_signal_arr = new_spike_exit.values
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            hold_counter += 1
            if exit_signal_arr[i] or hold_counter >= max_hold:
                exits_arr[i] = True
                in_position = False
                hold_counter = 0
        if not in_position and entries_arr[i]:
            in_position = True
            hold_counter = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits