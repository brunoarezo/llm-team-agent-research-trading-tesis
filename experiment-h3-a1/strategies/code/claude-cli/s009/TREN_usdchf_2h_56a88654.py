import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ema_len": (10, 100, "int"),
    "mom_lookback": (5, 60, "int"),
    "confirm_bars": (1, 10, "int"),
    "max_hold": (10, 200, "int"),
}


def indicators(df, ema_len, mom_lookback, confirm_bars, max_hold):
    close = df["close"]

    ema = close.ewm(span=ema_len, adjust=False).mean()
    momentum = close - close.shift(mom_lookback)

    below_ema = (close < ema).to_numpy()
    streak = np.zeros(len(df), dtype=int)
    count = 0
    for i in range(len(df)):
        if below_ema[i]:
            count += 1
        else:
            count = 0
        streak[i] = count

    out = pd.DataFrame(
        {
            "ema": ema,
            "momentum": momentum,
            "below_ema_streak": streak,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ema_len, mom_lookback, confirm_bars, max_hold):
    ind = indicators(df, ema_len, mom_lookback, confirm_bars, max_hold)
    close = df["close"]

    trend_up = close > ind["ema"]
    mom_up = close > close.shift(mom_lookback)
    condition = (trend_up & mom_up).fillna(False)

    # Entrada solo en la transición de falso a verdadero
    entries = condition & ~condition.shift(1, fill_value=False)

    exit_confirm = (ind["below_ema_streak"] >= confirm_bars).to_numpy()
    entries_arr = entries.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_confirm[i] or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits