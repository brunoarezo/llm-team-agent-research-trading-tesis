import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 8, "int"),
    "vol_len": (100, 500, "int"),
    "z_entry": (2.0, 3.5, "float"),
    "clv_min": (0.2, 0.5, "float"),
    "max_hold": (4, 24, "int"),
}


def indicators(df, drop_bars, vol_len, z_entry, clv_min, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_close = np.log(close)
    ret_k = log_close - log_close.shift(drop_bars)

    bar_ret = log_close - log_close.shift(1)
    vol_sigma = bar_ret.rolling(vol_len, min_periods=vol_len).std()

    dislocation_threshold = -z_entry * vol_sigma
    dislocation = ret_k <= dislocation_threshold

    vol_rank = volume.rolling(vol_len, min_periods=vol_len).rank(pct=True)
    urgency = vol_rank > 0.90

    rng = high - low
    clv = (close - low) / rng.replace(0, np.nan)
    absorption = clv >= clv_min

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["vol_sigma"] = vol_sigma
    out["dislocation_threshold"] = dislocation_threshold
    out["dislocation"] = dislocation.astype(float)
    out["vol_rank"] = vol_rank
    out["urgency"] = urgency.astype(float)
    out["clv"] = clv
    out["absorption"] = absorption.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, drop_bars, vol_len, z_entry, clv_min, max_hold):
    ind = indicators(df, drop_bars, vol_len, z_entry, clv_min, max_hold)

    rng = df["high"] - df["low"]
    valid_bar = rng > 0

    raw_signal = (
        ind["dislocation"].astype(bool)
        & ind["urgency"].astype(bool)
        & ind["absorption"].astype(bool)
        & valid_bar
        & ind["vol_sigma"].notna()
        & ind["vol_rank"].notna()
        & ind["clv"].notna()
    )

    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    tp_atr = 1.5
    sl_atr = 1.8

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    entries_arr = entries.to_numpy()

    in_pos = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            tp_level = entry_price + tp_atr * entry_atr
            sl_level = entry_price - sl_atr * entry_atr
            hit_tp = close[i] >= tp_level
            hit_sl = close[i] <= sl_level
            hit_time = bars_held >= max_hold
            if hit_tp or hit_sl or hit_time:
                exits.iloc[i] = True
                in_pos = False
        if not in_pos and entries_arr[i]:
            if not np.isnan(atr[i]):
                in_pos = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_held = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index).astype(bool)
    return entries, exits