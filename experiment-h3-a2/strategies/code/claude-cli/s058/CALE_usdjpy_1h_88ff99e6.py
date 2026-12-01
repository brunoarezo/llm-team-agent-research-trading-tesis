import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 19, "int"),
    "hora_salida": (11, 19, "int"),
    "umbral_ret_viernes": (-0.0010, 0.0020, "float"),
    "atr_periodo": (10, 40, "int"),
    "stop_atr_mult": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, umbral_ret_viernes, atr_periodo, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    day = df.index.normalize()
    session_open = open_.groupby(day).transform("first")
    session_return = (close - session_open) / session_open

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "session_open": session_open,
            "session_return": session_return,
            "weekday": weekday,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, umbral_ret_viernes, atr_periodo, stop_atr_mult):
    ind = indicators(df, hora_entrada, hora_salida, umbral_ret_viernes, atr_periodo, stop_atr_mult)

    close = df["close"]
    low = df["low"]

    is_friday_entry_time = (ind["weekday"] == 4) & (ind["hour"] == hora_entrada)
    entry_condition = (
        is_friday_entry_time
        & (ind["session_return"] < umbral_ret_viernes)
        & ind["atr"].notna()
    )
    is_monday_exit_time = (ind["weekday"] == 0) & (ind["hour"] == hora_salida)

    idx = df.index
    entry_arr = entry_condition.values
    monday_exit_arr = is_monday_exit_time.values
    close_arr = close.values
    low_arr = low.values
    atr_arr = ind["atr"].values

    entries_arr = np.zeros(len(idx), dtype=bool)
    exits_arr = np.zeros(len(idx), dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(len(idx)):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                stop_level = entry_price - stop_atr_mult * atr_arr[i]
        else:
            hit_stop = low_arr[i] <= stop_level
            hit_time = monday_exit_arr[i]
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits