import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_exp": (1.5, 5.0, "float"),
    "k_calma": (0.3, 1.2, "float"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (0.3, 3.0, "float"),
}


def indicators(df, n_atr, k_exp, k_calma, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    vol_avg = volume.rolling(window=n_atr, min_periods=n_atr).mean()

    rng = high - low
    rng_safe = rng.where(rng > 0, np.nan)
    close_pos = (close - low) / rng_safe

    expansion_raw = tr / atr
    calm_raw = volume / vol_avg

    is_expansion = (tr > (k_exp * atr)) & (close_pos <= (1.0 / 3.0))
    is_calm = volume < (k_calma * vol_avg)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["vol_avg"] = vol_avg
    out["close_pos"] = close_pos
    out["expansion_ratio"] = expansion_raw
    out["calm_ratio"] = calm_raw
    out["is_expansion"] = is_expansion
    out["is_calm"] = is_calm
    return out


def generate_signals(df, n_atr, k_exp, k_calma, hold_max, stop_atr):
    ind = indicators(df, n_atr, k_exp, k_calma, hold_max, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy(copy=True)
    low = df["low"].to_numpy(copy=True)
    close = df["close"].to_numpy(copy=True)

    is_expansion = ind["is_expansion"].to_numpy(copy=True)
    is_calm = ind["is_calm"].to_numpy(copy=True)
    atr_vals = ind["atr"].to_numpy(copy=True)

    in_position = False
    exp_high = np.nan
    exp_low = np.nan
    exp_atr = np.nan
    bars_held = 0

    for i in range(1, n):
        if not in_position:
            prev_expansion = bool(is_expansion[i - 1]) if not np.isnan(is_expansion[i - 1]) else False
            curr_calm = bool(is_calm[i]) if not np.isnan(is_calm[i]) else False
            atr_ok = not np.isnan(atr_vals[i - 1])

            if prev_expansion and curr_calm and atr_ok:
                entries.iloc[i] = True
                in_position = True
                exp_high = high[i - 1]
                exp_low = low[i - 1]
                exp_atr = atr_vals[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            hit_target = close[i] > exp_high
            hit_stop = close[i] < (exp_low - stop_atr * exp_atr)
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                exp_high = np.nan
                exp_low = np.nan
                exp_atr = np.nan
                bars_held = 0

    return entries, exits