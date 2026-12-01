import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "lookback_bars": (2, 12, "int"),
    "max_prev_move": (0.3, 3.0, "float"),
    "hold_bars": (2, 16, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

_ATR_PERIOD = 14


def indicators(df, hora_entrada, lookback_bars, max_prev_move, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    raw_move = close - close.shift(lookback_bars)
    atr_safe = atr.replace(0, np.nan)
    move_atr = raw_move / atr_safe

    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "move_atr": move_atr,
            "hour": hour,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, lookback_bars, max_prev_move, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, lookback_bars, max_prev_move, hold_bars, stop_atr)
    atr = ind["atr"]
    move_atr = ind["move_atr"]

    hour = df.index.hour
    dayofweek = df.index.dayofweek

    session_ok = (dayofweek <= 3) & (hour == hora_entrada)
    move_ok = move_atr.abs() <= max_prev_move
    move_ok = move_ok.fillna(False)

    raw_entries = pd.Series(session_ok, index=df.index) & move_ok

    n = len(df)
    open_ = df["open"].to_numpy()
    close_ = df["close"].to_numpy()
    atr_vals = atr.to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    entries_final = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            stop_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                unrealized = close_[i] - entry_price
                stop_hit = unrealized <= -stop_atr * entry_atr
            if bars_held >= hold_bars or stop_hit:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and raw_entries_arr[i] and not np.isnan(atr_vals[i]):
            in_position = True
            entry_bar = i
            entry_price = open_[i]
            entry_atr = atr_vals[i]
            entries_final[i] = True

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits