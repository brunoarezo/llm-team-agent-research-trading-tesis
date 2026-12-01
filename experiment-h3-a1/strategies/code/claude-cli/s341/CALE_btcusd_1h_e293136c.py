import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look": (10, 60, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "sma_len": (150, 700, "int"),
    "hold_max": (6, 40, "int"),
    "sl_k": (1.0, 4.0, "float"),
}


def indicators(df, look, k_drop, sma_len, hold_max, sl_k):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    log_ret = np.log(close / close.shift(1))
    roll_std = log_ret.rolling(look, min_periods=look).std()
    roll_max_close = close.rolling(look, min_periods=look).max()

    drop = roll_max_close - close
    drop_threshold = k_drop * roll_std * close

    sma = close.rolling(sma_len, min_periods=sma_len).mean()

    atr = (high - low).rolling(14, min_periods=14).mean()

    dow = df.index.dayofweek  # 0=lunes ... 5=sabado, 6=domingo
    is_weekend = pd.Series((dow == 5) | (dow == 6), index=df.index)

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["roll_std"] = roll_std
    out["roll_max_close"] = roll_max_close
    out["drop"] = drop
    out["drop_threshold"] = drop_threshold
    out["sma"] = sma
    out["atr"] = atr
    out["is_weekend"] = is_weekend.astype(float)
    out["close_pos_in_range"] = close_pos_in_range
    out["prev_low"] = low.shift(1)

    return out


def generate_signals(df, look, k_drop, sma_len, hold_max, sl_k):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, look, k_drop, sma_len, hold_max, sl_k)

    is_weekend = ind["is_weekend"] == 1.0
    drop_ok = ind["drop"] > ind["drop_threshold"]
    stop_falling = (close > ind["prev_low"]) & (ind["close_pos_in_range"] > (2.0 / 3.0))
    regime_ok = close > ind["sma"]

    valid = ind["roll_std"].notna() & ind["roll_max_close"].notna() & ind["sma"].notna() & ind["prev_low"].notna() & ind["close_pos_in_range"].notna()

    entries_raw = is_weekend & drop_ok & stop_falling & regime_ok & valid
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = 0.0
    target_level = 0.0

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr"].values
    roll_max_close_vals = ind["roll_max_close"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                target_level = roll_max_close_vals[i]
        else:
            bars_held = i - entry_idx
            atr_i = atr_vals[i]
            sl_price = entry_price - sl_k * atr_i if not np.isnan(atr_i) else -np.inf

            take_profit_hit = close_vals[i] >= target_level if not np.isnan(target_level) else False
            time_hit = bars_held >= hold_max
            stop_hit = close_vals[i] < sl_price

            if take_profit_hit or time_hit or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits