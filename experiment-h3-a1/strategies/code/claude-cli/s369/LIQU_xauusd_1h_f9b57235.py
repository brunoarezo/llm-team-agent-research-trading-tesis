import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.3, 3.5, "float"),
    "close_pos": (0.2, 0.5, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "ma_period": (20, 80, "int"),
}


def indicators(df, range_mult, close_pos, hold_max, stop_atr, ma_period):
    out = pd.DataFrame(index=df.index)

    rng = df["high"] - df["low"]
    avg_rng = rng.rolling(ma_period, min_periods=ma_period).mean()

    out["range"] = rng
    out["avg_range"] = avg_rng
    out["range_ratio"] = rng / avg_rng

    lower_third_level = df["low"] + close_pos * rng
    out["lower_third_level"] = lower_third_level

    out["is_down_candle"] = (df["close"] < df["open"]).astype(float)
    out["vol_not_growing"] = (df["volume"] <= df["volume"].shift(1)).astype(float)

    is_crash_bar = (
        (out["range_ratio"] > range_mult)
        & (df["close"] < lower_third_level)
        & (out["is_down_candle"] > 0)
        & (out["vol_not_growing"] > 0)
    )
    out["is_crash_bar"] = is_crash_bar.astype(float)

    out["crash_mid"] = (df["high"] + df["low"]) / 2.0
    out["crash_low"] = df["low"]

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["atr14"] = tr.rolling(14, min_periods=14).mean()

    return out


def generate_signals(df, range_mult, close_pos, hold_max, stop_atr, ma_period):
    ind = indicators(df, range_mult, close_pos, hold_max, stop_atr, ma_period)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    crash_signal_prev = ind["is_crash_bar"].shift(1).fillna(0) > 0

    in_position = False
    bars_held = 0
    crash_low = np.nan
    crash_mid = np.nan
    atr_at_entry = np.nan

    close = df["close"].values
    low = df["low"].values
    crash_signal_prev_arr = crash_signal_prev.values
    crash_low_arr = ind["crash_low"].values
    crash_mid_arr = ind["crash_mid"].values
    atr_arr = ind["atr14"].values

    for i in range(n):
        if not in_position:
            if crash_signal_prev_arr[i]:
                # the crash bar is bar i-1; reference its low/mid and ATR at that bar
                ref_low = crash_low_arr[i - 1] if i - 1 >= 0 else np.nan
                ref_mid = crash_mid_arr[i - 1] if i - 1 >= 0 else np.nan
                ref_atr = atr_arr[i - 1] if i - 1 >= 0 else np.nan

                if not (np.isnan(ref_low) or np.isnan(ref_mid) or np.isnan(ref_atr)):
                    entries.iloc[i] = True
                    in_position = True
                    bars_held = 0
                    crash_low = ref_low
                    crash_mid = ref_mid
                    atr_at_entry = ref_atr
        else:
            bars_held += 1
            stop_level = crash_low - stop_atr * atr_at_entry
            hit_target = close[i] > crash_mid
            hit_stop = close[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                crash_low = np.nan
                crash_mid = np.nan
                atr_at_entry = np.nan

    return entries, exits