import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (10, 40, "int"),
    "drop_sigma": (1.5, 3.5, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_win, drop_sigma, vol_mult, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_win, min_periods=vol_win).std()

    vol_sma = volume.rolling(50, min_periods=50).mean()

    drop_threshold = -drop_sigma * ret_std

    is_crash_bar = ret < drop_threshold
    volume_ok = volume > (vol_mult * vol_sma)

    crash_confirmed = is_crash_bar & volume_ok

    # Confirmation bar condition (evaluated using current bar vs previous bar,
    # which is the "k" bar relative to this "k+1" bar)
    low_prev = low.shift(1)
    close_prev = close.shift(1)
    recon_low_ok = low >= low_prev
    recon_close_ok = close > close_prev

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["vol_sma"] = vol_sma
    out["is_crash_bar"] = is_crash_bar
    out["volume_ok"] = volume_ok
    out["crash_confirmed"] = crash_confirmed
    out["recon_low_ok"] = recon_low_ok
    out["recon_close_ok"] = recon_close_ok

    return out


def generate_signals(df, vol_win, drop_sigma, vol_mult, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, vol_win, drop_sigma, vol_mult, hold_max)

    # Bar k is the crash bar (confirmed by volume filter), bar k+1 is confirmation.
    # We are evaluating from the perspective of the "current" bar being k+1:
    #   - ind["crash_confirmed"].shift(1) tells us bar k (previous bar) was a crash bar
    #   - ind["recon_low_ok"] / ind["recon_close_ok"] (current bar) are the confirmation
    # Entry fires at the open of bar k+2, i.e. one bar AFTER the confirmation bar closes.
    crash_at_k = ind["crash_confirmed"].shift(1).fillna(False).astype(bool)
    confirmation_at_k1 = (ind["recon_low_ok"] & ind["recon_close_ok"]).fillna(False)

    confirmed_pattern_at_k1 = crash_at_k & confirmation_at_k1

    # Entry signal is placed on bar k+2 (one bar after confirmation bar k+1 closes),
    # since confirmed_pattern_at_k1 is known only once bar k+1 has closed.
    entries = confirmed_pattern_at_k1.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # Track reference levels: low_k and close_{k-1} for each active entry.
    # low_k = low two bars before entry bar (k+2 -> k is 2 bars back)
    low_k = low.shift(2)
    close_km1 = close.shift(3)

    in_position = False
    entry_idx = -1
    ref_low_k = np.nan
    ref_close_km1 = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    low_k_arr = low_k.to_numpy()
    close_km1_arr = close_km1.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                ref_low_k = low_k_arr[i]
                ref_close_km1 = close_km1_arr[i]
        else:
            bars_held = i - entry_idx
            cond_recovered = (not np.isnan(ref_close_km1)) and (close_arr[i] >= ref_close_km1)
            cond_invalidated = (not np.isnan(ref_low_k)) and (close_arr[i] < ref_low_k)
            cond_timeout = bars_held >= hold_max

            if cond_recovered or cond_invalidated or cond_timeout:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                ref_low_k = np.nan
                ref_close_km1 = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits