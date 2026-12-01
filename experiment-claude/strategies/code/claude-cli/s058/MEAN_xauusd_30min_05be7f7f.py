import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k_range": (1.0, 2.2, "float"),
    "profit_mult": (0.2, 0.8, "float"),
    "stop_mult": (0.6, 1.8, "float"),
    "m_bars": (3, 13, "int"),
}


def indicators(df, atr_period, k_range, profit_mult, stop_mult, m_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)  # solo pasado

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    rng = high - low
    close_position = (close - low) / rng.replace(0.0, np.nan)
    range_ratio = rng / atr.replace(0.0, np.nan)

    # ventana ilíquida: entre el cierre de NY (~21:00 UTC) y la apertura
    # de Londres (~07:00 UTC). Se asume índice horario en UTC.
    hour = pd.Series(df.index.hour, index=df.index)
    in_window = ((hour >= 21) | (hour < 7)).astype(float)

    target_dist = profit_mult * atr
    stop_dist = stop_mult * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "range": rng,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "prev_close": prev_close,
            "in_window": in_window,
            "target_dist": target_dist,
            "stop_dist": stop_dist,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_range, profit_mult, stop_mult, m_bars):
    ind = indicators(df, atr_period, k_range, profit_mult, stop_mult, m_bars)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    range_ratio = ind["range_ratio"].to_numpy()
    close_position = ind["close_position"].to_numpy()
    prev_close = ind["prev_close"].to_numpy()
    in_window = ind["in_window"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_i = -1

    for i in range(n):
        if not in_position:
            valid = (
                np.isfinite(atr[i])
                and np.isfinite(range_ratio[i])
                and np.isfinite(close_position[i])
                and np.isfinite(prev_close[i])
            )
            if (
                valid
                and in_window[i] == 1.0
                and range_ratio[i] > k_range
                and close_position[i] < 0.33
                and close[i] < prev_close[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                entry_i = i
        else:
            bars_held = i - entry_i
            target_hit = close[i] >= entry_price + profit_mult * entry_atr
            stop_hit = close[i] <= entry_price - stop_mult * entry_atr
            time_hit = bars_held >= m_bars

            if target_hit or stop_hit or time_hit:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s