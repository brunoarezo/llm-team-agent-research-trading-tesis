import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 40, "int"),
    "drop_k": (1.0, 4.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
    "stop_k": (1.0, 4.0, "float"),
}


def indicators(df, atr_len, drop_k, vol_mult, hold_max, stop_k):
    bar_ret = df["close"] / df["open"] - 1.0

    ret_std = bar_ret.rolling(atr_len, min_periods=atr_len).std()
    vol_mean = df["volume"].rolling(atr_len, min_periods=atr_len).mean()

    drop_threshold = -drop_k * ret_std
    vol_threshold = vol_mult * vol_mean

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["ret_std"] = ret_std
    out["vol_mean"] = vol_mean
    out["drop_threshold"] = drop_threshold
    out["vol_threshold"] = vol_threshold
    out["drop_flag"] = (bar_ret < drop_threshold) & (df["volume"] > vol_threshold)
    out["stop_level_mult"] = stop_k * ret_std
    return out


def generate_signals(df, atr_len, drop_k, vol_mult, hold_max, stop_k):
    ind = indicators(df, atr_len, drop_k, vol_mult, hold_max, stop_k)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Entrada en la barra siguiente a la barra de caída extrema (ya cerrada)
    drop_flag_prev = ind["drop_flag"].shift(1).fillna(False)

    open_ = df["open"]
    close = df["close"]
    ret_std = ind["ret_std"]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    reposition_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if drop_flag_prev.iloc[i]:
                # La barra de caída es la anterior (i-1); su apertura es el nivel a recuperar
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_.iloc[i]
                reposition_level = open_.iloc[i - 1] if i - 1 >= 0 else np.nan
                std_at_entry = ret_std.iloc[i - 1] if i - 1 >= 0 else np.nan
                if pd.notna(std_at_entry):
                    stop_level = entry_price * (1.0 - stop_k * std_at_entry)
                else:
                    stop_level = np.nan
        else:
            bars_held = i - entry_idx
            hit_reposition = pd.notna(reposition_level) and close.iloc[i] >= reposition_level
            hit_timeout = bars_held >= hold_max
            hit_stop = pd.notna(stop_level) and close.iloc[i] < stop_level

            if hit_reposition or hit_timeout or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                reposition_level = np.nan
                stop_level = np.nan

    return entries, exits