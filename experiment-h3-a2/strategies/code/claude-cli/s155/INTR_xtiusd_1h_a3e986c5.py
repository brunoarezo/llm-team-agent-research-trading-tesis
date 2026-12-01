import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 13, "int"),
    "ret_n": (2, 12, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_entrada, ret_n, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_tramo = close.pct_change(ret_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_tramo"] = ret_tramo
    out["atr14"] = atr14
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, ret_n, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, ret_n, hold_bars, stop_atr)

    hora = ind["hora"]
    ret_tramo_prev = ind["ret_tramo"].shift(1)
    atr_prev = ind["atr14"].shift(1)

    es_hora_entrada = hora == hora_entrada
    tramo_no_alcista = ret_tramo_prev <= 0

    entries = (es_hora_entrada & tramo_no_alcista).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    entries_arr = entries.to_numpy()
    atr_arr = atr_prev.to_numpy()

    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = -1
    in_position = False

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1

            stop_hit = False
            if not math.isnan(entry_atr):
                stop_level = entry_price - stop_atr * entry_atr
                if low[i] <= stop_level:
                    stop_hit = True

            time_hit = bars_since_entry >= hold_bars

            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = -1

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr_arr[i]
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits