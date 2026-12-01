import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (3, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, hora_entrada, ma_n, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(int(ma_n), min_periods=int(ma_n)).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_n), min_periods=int(atr_n)).mean()

    hour = pd.Series(df.index.hour, index=df.index, dtype=float)

    return pd.DataFrame({"ma": ma, "atr": atr, "hour": hour})


def generate_signals(df, hora_entrada, ma_n, hold_bars, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, ma_n, hold_bars, stop_atr, atr_n)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    ma = ind["ma"].to_numpy()
    atr = ind["atr"].to_numpy()
    hour = ind["hour"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hour_target = int(hora_entrada)
    hold_n = int(hold_bars)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                stop_level = entry_price - stop_atr * entry_atr
                stop_hit = low[i] <= stop_level

            time_exit = bars_in_trade >= hold_n

            if stop_hit or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if hour[i] == hour_target and not np.isnan(ma[i]) and close[i] > ma[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i] if not np.isnan(atr[i]) else np.nan
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s