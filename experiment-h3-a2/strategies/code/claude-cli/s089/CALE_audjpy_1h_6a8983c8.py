import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 22, "int"),
    "hold_bars": (5, 40, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    is_entry_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)
    friday_entry_mask = is_friday & is_entry_hour

    friday_close_only = close.where(friday_entry_mask)
    prev_friday_close = friday_close_only.shift(1).ffill()

    week_return = close - prev_friday_close

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["friday_entry_mask"] = friday_entry_mask.astype(float)
    out["prev_friday_close"] = prev_friday_close
    out["week_return"] = week_return
    return out


def generate_signals(df, hora_entrada, hold_bars, stop_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_entrada, hold_bars, stop_atr)
    atr14 = ind["atr14"]
    friday_entry_mask = ind["friday_entry_mask"] > 0.5
    week_return = ind["week_return"]

    raw_entry = friday_entry_mask & (week_return < 0) & atr14.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(raw_entry.values)[0]
    close_vals = close.values
    atr_vals = atr14.values

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue
        entry_atr = atr_vals[pos]
        if np.isnan(entry_atr):
            continue
        entry_price = close_vals[pos]
        entries.iloc[pos] = True

        stop_level = entry_price - stop_atr * entry_atr
        exit_pos = min(pos + hold_bars, n - 1)
        actual_exit = exit_pos
        for j in range(pos + 1, exit_pos + 1):
            if close_vals[j] <= stop_level:
                actual_exit = j
                break

        exits.iloc[actual_exit] = True
        last_exit_pos = actual_exit

    return entries, exits