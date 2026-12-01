import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_atr_long": (20, 100, "int"),
    "p_low": (0.3, 0.9, "float"),
    "n_break": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, n_atr_long, p_low, n_break, hold_max):
    n_atr = int(n_atr)
    n_atr_long = int(n_atr_long)
    n_break = int(n_break)

    tr = _true_range(df)
    atr_short = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_long = tr.rolling(n_atr_long, min_periods=n_atr_long).mean()

    # Compresion medida en la barra PREVIA al cierre de la barra de ruptura,
    # para que el propio rango expandido de la barra de ruptura no contamine
    # el ATR corto y no se auto-contradiga con la condicion de ruptura.
    atr_short_prev = atr_short.shift(1)
    atr_long_prev = atr_long.shift(1)
    compression_ratio = atr_short_prev / (p_low * atr_long_prev)

    roll_high_prev = df["high"].shift(1).rolling(n_break, min_periods=n_break).max()
    roll_low_prev = df["low"].shift(1).rolling(n_break, min_periods=n_break).min()

    breakout_margin = df["close"] - roll_high_prev

    out = pd.DataFrame(
        {
            "atr_short": atr_short,
            "atr_long": atr_long,
            "atr_short_prev": atr_short_prev,
            "atr_long_prev": atr_long_prev,
            "compression_ratio": compression_ratio,
            "roll_high_prev": roll_high_prev,
            "roll_low_prev": roll_low_prev,
            "breakout_margin": breakout_margin,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, n_atr_long, p_low, n_break, hold_max):
    n_break = int(n_break)
    hold_max = int(hold_max)

    ind = indicators(df, n_atr, n_atr_long, p_low, n_break, hold_max)

    compression = ind["atr_short_prev"] < (p_low * ind["atr_long_prev"])
    breakout = df["close"] > ind["roll_high_prev"]

    raw_entry = (compression & breakout).fillna(False)

    close = df["close"].to_numpy()
    atr_short = ind["atr_short"].to_numpy()
    atr_long = ind["atr_long"].to_numpy()
    roll_low_prev = ind["roll_low_prev"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1

            cond_low_break = (
                not np.isnan(roll_low_prev[i]) and close[i] < roll_low_prev[i]
            )
            cond_expansion_done = (
                not np.isnan(atr_short[i])
                and not np.isnan(atr_long[i])
                and atr_short[i] > atr_long[i]
            )
            cond_time = bars_held >= hold_max

            if cond_low_break or cond_expansion_done or cond_time:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits