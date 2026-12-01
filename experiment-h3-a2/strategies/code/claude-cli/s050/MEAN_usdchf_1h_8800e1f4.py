import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),
    "k_range": (1.2, 3.5, "float"),
    "close_pos_thresh": (0.15, 0.5, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "n_hold": (3, 20, "int"),
}


def indicators(df, atr_period, k_range, close_pos_thresh, vol_mult, n_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)

    rel_range = bar_range / atr
    close_pos = (close - low) / safe_range

    avg_volume = volume.rolling(window=atr_period, min_periods=atr_period).mean()
    vol_ratio = volume / avg_volume

    mid = (high + low) / 2.0
    stop_level = low - 0.5 * atr

    close_below_prev = (close < prev_close).astype(float)

    setup = (
        (rel_range > k_range)
        & (close_pos < close_pos_thresh)
        & (close_below_prev.astype(bool))
        & (vol_ratio > vol_mult)
    ).astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "rel_range": rel_range,
            "close_pos": close_pos,
            "avg_volume": avg_volume,
            "vol_ratio": vol_ratio,
            "mid": mid,
            "stop_level": stop_level,
            "close_below_prev": close_below_prev,
            "setup": setup,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_range, close_pos_thresh, vol_mult, n_hold):
    ind = indicators(df, atr_period, k_range, close_pos_thresh, vol_mult, n_hold)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    setup = ind["setup"].fillna(0.0).to_numpy().astype(bool)
    mid_arr = ind["mid"].to_numpy()
    stop_arr = ind["stop_level"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_mid = np.nan
    entry_stop = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if setup[i] and not np.isnan(mid_arr[i]) and not np.isnan(stop_arr[i]):
                entries[i] = True
                in_position = True
                entry_mid = mid_arr[i]
                entry_stop = stop_arr[i]
                bars_in_trade = 0
            continue

        # ya en posicion: evaluar salida sobre la barra actual (posterior a la entrada)
        bars_in_trade += 1

        hit_target = high[i] >= entry_mid
        hit_stop = close[i] < entry_stop
        hit_time = bars_in_trade >= n_hold

        if hit_target or hit_stop or hit_time:
            exits[i] = True
            in_position = False
            entry_mid = np.nan
            entry_stop = np.nan
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits