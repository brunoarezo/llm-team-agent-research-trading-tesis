import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (3, 12, "int"),
    "ret_len": (4, 24, "int"),
    "vol_quantile": (0.25, 0.55, "float"),
    "hold_max": (6, 72, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, vol_len, ret_len, vol_quantile, hold_max, stop_atr):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]

    vol_ma_short = volume.rolling(vol_len).mean()
    vol_ref_window = volume.rolling(500, min_periods=50)
    vol_threshold = vol_ref_window.quantile(vol_quantile)
    vol_median_500 = vol_ref_window.median()

    ret_cum = close.pct_change(ret_len)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_ma_short"] = vol_ma_short
    out["vol_threshold_q"] = vol_threshold
    out["vol_median_500"] = vol_median_500
    out["ret_cum"] = ret_cum
    out["atr14"] = atr14
    out["dayofweek"] = df.index.dayofweek
    return out


def generate_signals(df, vol_len, ret_len, vol_quantile, hold_max, stop_atr):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    ind = indicators(df, vol_len, ret_len, vol_quantile, hold_max, stop_atr)

    vol_ma_short = ind["vol_ma_short"]
    vol_threshold = ind["vol_threshold_q"]
    vol_median_500 = ind["vol_median_500"]
    ret_cum = ind["ret_cum"]
    atr14 = ind["atr14"]
    dow = ind["dayofweek"]

    is_weekend = dow.isin([5, 6])
    low_activity = vol_ma_short < vol_threshold
    weak_price = ret_cum < 0

    setup = is_weekend & low_activity & weak_price & vol_ma_short.notna() & vol_threshold.notna() & ret_cum.notna()

    # Entry on the open of the bar following the setup bar.
    entry_signal = setup.shift(1).fillna(False).astype(bool)

    n = len(idx)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_i = -1
    entry_price = np.nan

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    vol_vals = volume.to_numpy()
    vol_median_vals = vol_median_500.to_numpy()
    dow_vals = dow.to_numpy()
    atr_vals = atr14.to_numpy()
    entry_signal_vals = entry_signal.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                entry_price = close_vals[i]
            continue

        # Already in position: evaluate exit conditions on this bar.
        bars_held = i - entry_i

        stop_level = entry_price - stop_atr * atr_vals[entry_i] if not math.isnan(atr_vals[entry_i]) else np.nan

        monday_flow_return = (
            dow_vals[i] == 0
            and not math.isnan(vol_median_vals[i])
            and vol_vals[i] > vol_median_vals[i]
        )
        max_hold_hit = bars_held >= hold_max
        stop_hit = (not math.isnan(stop_level)) and (close_vals[i] < stop_level)

        if monday_flow_return or max_hold_hit or stop_hit:
            exits.iloc[i] = True
            in_position = False
            entry_i = -1
            entry_price = np.nan

    return entries, exits