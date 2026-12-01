import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hold_bars": (2, 18, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (7, 21, "int"),
}


def indicators(df, dia_entrada, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = (dow == dia_entrada)
    is_first_bar_of_day = (dow != dow.shift(1))
    is_week_start_bar = is_target_day & is_first_bar_of_day

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["day_of_week"] = dow
    out["is_week_start_bar"] = is_week_start_bar.astype(float)
    out["stop_level"] = close - stop_atr * atr
    return out


def generate_signals(df, dia_entrada, hold_bars, stop_atr, atr_period):
    close = df["close"]
    ind = indicators(df, dia_entrada, hold_bars, stop_atr, atr_period)

    entries = ind["is_week_start_bar"].fillna(0).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    for entry_pos in entry_idx_positions:
        entry_price = close.iloc[entry_pos]
        atr_at_entry = ind["atr"].iloc[entry_pos]

        if pd.isna(atr_at_entry):
            stop_price = -np.inf
        else:
            stop_price = entry_price - stop_atr * atr_at_entry

        time_exit_pos = entry_pos + hold_bars
        last_pos = min(time_exit_pos, n - 1)

        exit_pos_found = None
        for pos in range(entry_pos + 1, last_pos + 1):
            if close.iloc[pos] < stop_price:
                exit_pos_found = pos
                break

        if exit_pos_found is None:
            exit_pos_found = last_pos

        exits.iloc[exit_pos_found] = True

    return entries, exits