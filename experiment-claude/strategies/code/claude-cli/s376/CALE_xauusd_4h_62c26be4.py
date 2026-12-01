import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hold_bars": (2, 10, "int"),
    "atr_len": (5, 30, "int"),
    "atr_min_frac": (0.0005, 0.01, "float"),
}


def indicators(df, dia_entrada, hold_bars, atr_len, atr_min_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_frac = atr / close

    weekday = pd.Series(df.index.weekday, index=df.index)

    is_target_day = weekday == dia_entrada
    is_first_bar_of_day = is_target_day & (
        weekday != weekday.shift(1).fillna(-1)
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_frac"] = atr_frac
    out["weekday"] = weekday
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(int)

    return out


def generate_signals(df, dia_entrada, hold_bars, atr_len, atr_min_frac):
    ind = indicators(df, dia_entrada, hold_bars, atr_len, atr_min_frac)

    cost_filter = ind["atr_frac"] > atr_min_frac
    entries = (ind["is_first_bar_of_day"] == 1) & cost_filter
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]

    exits.iloc[exit_positions] = True

    return entries, exits