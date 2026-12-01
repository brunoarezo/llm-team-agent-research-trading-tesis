import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (20, 80, "int"),
    "n_look": (2, 8, "int"),
    "mult_up": (1.3, 3.0, "float"),
    "mult_dn": (0.5, 1.1, "float"),
    "hold_max": (8, 48, "int"),
}


def indicators(df, n_vol, n_look, mult_up, mult_dn, hold_max):
    rng = df["high"] - df["low"]
    avg_range = rng.rolling(n_vol, min_periods=n_vol).mean()
    avg_vol = df["volume"].rolling(n_vol, min_periods=n_vol).mean()

    expand_thr = mult_up * avg_range
    contract_thr = mult_dn * avg_range

    is_expansion = rng > expand_thr

    n_look_int = int(round(n_look))
    # True if any expansion spike occurred within the last n_look closed bars
    # (shifted by 1 so current bar's own range is not included in the lookback window set)
    had_spike_recently = (
        is_expansion.shift(1).rolling(n_look_int, min_periods=1).max().fillna(0).astype(bool)
    )

    # close of the bar where the most recent spike within the window happened,
    # approximated via the close at the max-range bar in the lookback window.
    rng_shifted = rng.shift(1)
    close_shifted = df["close"].shift(1)

    def _spike_close(window_rng, window_close):
        if window_rng.isna().all():
            return np.nan
        idx = window_rng.values.argmax()
        return window_close.values[idx]

    spike_close = pd.Series(index=df.index, dtype=float)
    for i in range(len(df)):
        lo = max(0, i - n_look_int + 1)
        w_rng = rng_shifted.iloc[lo:i + 1]
        w_close = close_shifted.iloc[lo:i + 1]
        if w_rng.isna().all() or len(w_rng) == 0:
            spike_close.iloc[i] = np.nan
        else:
            spike_close.iloc[i] = _spike_close(w_rng, w_close)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_range
    out["avg_volume"] = avg_vol
    out["expand_thr"] = expand_thr
    out["contract_thr"] = contract_thr
    out["is_expansion"] = is_expansion.astype(float)
    out["had_spike_recently"] = had_spike_recently.astype(float)
    out["spike_close"] = spike_close
    out["prev_range"] = rng_shifted
    out["prev_close"] = close_shifted
    out["prev_volume"] = df["volume"].shift(1)
    return out


def generate_signals(df, n_vol, n_look, mult_up, mult_dn, hold_max):
    ind = indicators(df, n_vol, n_look, mult_up, mult_dn, hold_max)

    contraction = ind["prev_range"] < ind["contract_thr"]
    resolved_up = ind["prev_close"] > ind["spike_close"]
    cooled_volume = ind["prev_volume"] < ind["avg_volume"]

    entry_cond = (
        ind["had_spike_recently"].astype(bool)
        & contraction
        & resolved_up
        & cooled_volume
        & ind["avg_range"].notna()
        & ind["spike_close"].notna()
    )

    hold_max_int = int(round(hold_max))
    stop_k = 1.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_vals = entry_cond.values
    rng_vals = (df["high"] - df["low"]).values
    avg_range_vals = ind["avg_range"].values
    close_vals = df["close"].values

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            cond_a = (not np.isnan(avg_range_vals[i])) and (rng_vals[i] > mult_up * avg_range_vals[i])
            cond_b = bars_held >= hold_max_int
            cond_c = (not np.isnan(avg_range_vals[i])) and (
                close_vals[i] < entry_price - stop_k * avg_range_vals[i]
            )
            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits