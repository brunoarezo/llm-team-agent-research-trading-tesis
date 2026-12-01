import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 16, "int"),
    "hora_salida": (6, 13, "int"),
    "atr_n": (5, 30, "int"),
    "take_atr": (0.5, 5.0, "float"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hora_salida, atr_n, take_atr, stop_atr):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx, dtype=float)
    dow = pd.Series(idx.dayofweek, index=idx, dtype=float)

    date_key = idx.normalize()
    friday_open = df.groupby(date_key)["open"].transform("first")
    friday_session_return = df["close"] / friday_open - 1.0

    true_range = _true_range(df)
    atr = true_range.rolling(int(atr_n), min_periods=int(atr_n)).mean()

    is_friday = idx.dayofweek == 4
    is_monday = idx.dayofweek == 0
    late_friday_flag = pd.Series(
        (is_friday & (idx.hour >= hora_entrada)).astype(float), index=idx
    )
    early_monday_flag = pd.Series(
        (is_monday & (idx.hour >= hora_salida)).astype(float), index=idx
    )

    take_level = df["close"] + take_atr * atr
    stop_level = df["close"] - stop_atr * atr

    out = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dow,
            "friday_session_return": friday_session_return,
            "atr": atr,
            "late_friday_flag": late_friday_flag,
            "early_monday_flag": early_monday_flag,
            "take_level": take_level,
            "stop_level": stop_level,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, take_atr, stop_atr):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, take_atr, stop_atr)

    idx = df.index
    date_key = idx.normalize()

    friday_return = ind["friday_session_return"]
    atr = ind["atr"]

    is_friday = idx.dayofweek == 4
    is_monday = idx.dayofweek == 0
    friday_threshold = idx.hour >= hora_entrada
    monday_threshold = idx.hour >= hora_salida

    friday_candidate = pd.Series(is_friday & friday_threshold, index=idx)
    monday_candidate = pd.Series(is_monday & monday_threshold, index=idx)

    friday_rank = friday_candidate.groupby(date_key).cumsum()
    monday_rank = monday_candidate.groupby(date_key).cumsum()

    first_friday_bar = friday_candidate & (friday_rank == 1)
    first_monday_bar = monday_candidate & (monday_rank == 1)

    entries_raw = (first_friday_bar & (friday_return < 0)).to_numpy()
    scheduled_exit = first_monday_bar.to_numpy()

    close_arr = df["close"].to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw[i] and not np.isnan(atr_arr[i]) and atr_arr[i] > 0:
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                entries_out[i] = True
        else:
            price_move = close_arr[i] - entry_price
            take_hit = price_move >= take_atr * entry_atr
            stop_hit = price_move <= -stop_atr * entry_atr
            if take_hit or stop_hit or scheduled_exit[i]:
                exits_out[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries_out, index=idx)
    exits = pd.Series(exits_out, index=idx)
    return entries, exits