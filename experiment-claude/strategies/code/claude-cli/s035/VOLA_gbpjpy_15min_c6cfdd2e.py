import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (48, 150, "int"),
    "tr_mult": (2.0, 5.0, "float"),
    "close_quartile": (0.15, 0.4, "float"),
    "vol_mult": (1.3, 3.0, "float"),
    "target_mult": (0.3, 0.8, "float"),
}


def indicators(df, atr_period, tr_mult, close_quartile, vol_mult, target_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    tr = high - low
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    vol_avg = volume.rolling(atr_period, min_periods=atr_period).mean()

    close_pos = (close - low) / tr.replace(0, np.nan)

    tr_ratio = tr / atr.replace(0, np.nan)
    vol_ratio = volume / vol_avg.replace(0, np.nan)

    is_bearish = close < df["open"]

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_ratio"] = tr_ratio
    out["close_pos"] = close_pos
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["is_bearish"] = is_bearish.astype(float)
    return out


def generate_signals(df, atr_period, tr_mult, close_quartile, vol_mult, target_mult):
    ind = indicators(df, atr_period, tr_mult, close_quartile, vol_mult, target_mult)

    trigger = (
        (ind["tr_ratio"] > tr_mult)
        & (ind["is_bearish"] > 0.5)
        & (ind["close_pos"] < close_quartile)
        & (ind["vol_ratio"] > vol_mult)
    )
    trigger = trigger.fillna(False)

    entries = trigger.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    tr_values = ind["tr"].values
    high_values = df["high"].values
    low_values = df["low"].values
    close_values = df["close"].values
    trigger_idx = np.where(trigger.values)[0]

    max_hold = 8

    for i in trigger_idx:
        entry_price = close_values[i]
        trig_tr = tr_values[i]
        if not np.isfinite(trig_tr):
            continue

        target_price = entry_price + target_mult * trig_tr
        stop_price = entry_price - 1.0 * trig_tr

        end_idx = min(i + max_hold, n - 1)
        exit_idx = end_idx

        for j in range(i + 1, end_idx + 1):
            hit_target = high_values[j] >= target_price
            hit_stop = low_values[j] <= stop_price
            if hit_target or hit_stop:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    return entries, exits