import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pctl_window": (200, 800, "int"),
    "tick_pctl": (85.0, 99.0, "float"),
    "atr_period": (10, 30, "int"),
    "k_drop": (0.5, 2.0, "float"),
    "k_stop": (1.0, 2.5, "float"),
}


def indicators(df, pctl_window, tick_pctl, atr_period, k_drop, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()

    bar_return = close - open_

    pctl_window_int = int(pctl_window)
    min_p = max(10, pctl_window_int // 4)

    def rolling_percentile_rank(series, window, min_periods):
        # Para cada barra, rango percentil del último valor dentro de la
        # ventana pasada (incluye la barra actual, no usa datos futuros).
        def last_pct_rank(x):
            if len(x) < 2:
                return np.nan
            last_val = x[-1]
            return (np.sum(x <= last_val) / len(x)) * 100.0

        return series.rolling(window=window, min_periods=min_periods).apply(
            last_pct_rank, raw=True
        )

    tick_volume_pctl = rolling_percentile_rank(volume, pctl_window_int, min_p)

    bar_range = high - low
    midpoint = (high + low) / 2.0
    close_position_in_range = np.where(
        bar_range > 0, (close - low) / bar_range.replace(0, np.nan), np.nan
    )
    close_position_in_range = pd.Series(close_position_in_range, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["tick_volume_pctl"] = tick_volume_pctl
    out["close_position_in_range"] = close_position_in_range
    out["midpoint"] = midpoint
    out["tick_pctl_threshold"] = tick_pctl
    out["drop_threshold"] = -k_drop * atr
    return out


def generate_signals(df, pctl_window, tick_pctl, atr_period, k_drop, k_stop):
    ind = indicators(df, pctl_window, tick_pctl, atr_period, k_drop, k_stop)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = ind["atr"]
    bar_return = ind["bar_return"]
    tick_volume_pctl = ind["tick_volume_pctl"]
    close_pos = ind["close_position_in_range"]
    midpoint = ind["midpoint"]

    entry_condition = (
        (tick_volume_pctl >= tick_pctl)
        & (bar_return < -k_drop * atr)
        & (close_pos < 0.5)
        & atr.notna()
        & tick_volume_pctl.notna()
        & close_pos.notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_atr = atr.values
    entry_midpoint = midpoint.values
    close_vals = close.values
    entries_arr = entries.values

    h = 6
    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                a = entry_atr[i]
                if np.isnan(a):
                    a = 0.0
                target_level = entry_midpoint[i]
                stop_level = entry_price - k_stop * a
        else:
            bars_held = i - entry_idx
            price = close_vals[i]
            hit_target = price >= target_level
            hit_stop = price <= stop_level
            hit_time = bars_held >= h

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits