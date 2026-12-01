import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (8, 40, "int"),
    "k_crash": (1, 6, "int"),
    "umbral_atr": (0.8, 4.0, "float"),
    "ratio_pico": (1.2, 4.0, "float"),
    "salida_atr": (0.5, 3.0, "float"),
}

_STOP_ATR = 1.5
_HOLD_MAX = 24


def indicators(df, n_atr, k_crash, umbral_atr, ratio_pico, salida_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    ret_k = close - close.shift(k_crash)

    vol_mean_k = volume.rolling(k_crash, min_periods=k_crash).mean()
    vol_mean_prev_n = volume.shift(k_crash).rolling(n_atr, min_periods=n_atr).mean()

    crash = (ret_k < -umbral_atr * atr) & (vol_mean_k > ratio_pico * vol_mean_prev_n)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_k"] = ret_k
    out["vol_mean_k"] = vol_mean_k
    out["vol_mean_prev_n"] = vol_mean_prev_n
    out["crash"] = crash.astype(float)
    out["volume"] = volume
    return out


def generate_signals(df, n_atr, k_crash, umbral_atr, ratio_pico, salida_atr):
    ind = indicators(df, n_atr, k_crash, umbral_atr, ratio_pico, salida_atr)

    close = df["close"]
    open_ = df["open"]
    volume = ind["volume"]
    vol_mean_prev_n = ind["vol_mean_prev_n"]
    atr = ind["atr"]
    crash = ind["crash"] > 0.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_trade = 0
    crash_active = False

    idx = df.index
    crash_vals = crash.values
    vol_vals = volume.values
    vol_ref_vals = vol_mean_prev_n.values
    close_vals = close.values
    open_vals = open_.values
    atr_vals = atr.values

    for i in range(n):
        if not in_position:
            if crash_vals[i]:
                crash_active = True

            if crash_active and not crash_vals[i]:
                vref = vol_ref_vals[i]
                if (
                    not np.isnan(vref)
                    and not np.isnan(vol_vals[i])
                    and vol_vals[i] < vref
                    and close_vals[i] > open_vals[i]
                ):
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close_vals[i]
                    entry_atr = atr_vals[i]
                    bars_in_trade = 0
                    crash_active = False
        else:
            bars_in_trade += 1
            price = close_vals[i]
            a = entry_atr if not np.isnan(entry_atr) else atr_vals[i]

            hit_target = (not np.isnan(a)) and (price >= entry_price + salida_atr * a)
            hit_stop = (not np.isnan(a)) and (price <= entry_price - _STOP_ATR * a)
            hit_time = bars_in_trade >= _HOLD_MAX

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_in_trade = 0

    return entries, exits