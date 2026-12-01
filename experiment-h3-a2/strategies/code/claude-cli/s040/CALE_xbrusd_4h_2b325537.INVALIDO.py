import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_sem": (0, 4, "int"),
    "hora_in": (0, 20, "int"),
    "n_look": (3, 20, "int"),
    "hold_bars": (2, 15, "int"),
    "k_atr": (0.5, 3.0, "float"),
}


def indicators(df, dia_sem, hora_in, n_look, hold_bars, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ret_lookback = close.pct_change(n_look)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ret_lookback": ret_lookback,
            "atr20": atr20,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_sem, hora_in, n_look, hold_bars, k_atr):
    ind = indicators(df, dia_sem, hora_in, n_look, hold_bars, k_atr)
    close = df["close"]
    n = len(df)

    candidate = (
        (ind["dow"] == dia_sem)
        & (ind["hour"] == hora_in)
        & (ind["ret_lookback"] < 0)
    ).fillna(False)

    cand_arr = candidate.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr20"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            atr_i = atr_arr[i]
            price_move = close_arr[i] - entry_price
            target_hit = (not np.isnan(atr_i)) and (price_move >= k_atr * atr_i)
            time_hit = bars_held >= hold_bars
            if target_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = 0.0
                bars_held = 0
        else:
            if cand_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits