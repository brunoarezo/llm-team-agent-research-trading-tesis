import pandas as pd
import numpy as np

HORA_ENTRADA = 15
HORA_SALIDA = 16

PARAM_SPACE = {
    "k_umbral": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "ma_n": (10, 100, "int"),
    "stop_mult": (0.5, 4.0, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, k_umbral, atr_n, ma_n, stop_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    day_key = df.index.normalize()
    session_open = df["open"].groupby(day_key).transform("first")
    intraday_return = close / session_open - 1.0

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    threshold = k_umbral * atr / close
    stop_distance = stop_mult * atr
    trend_up = (close > sma).astype(float)
    hour_of_day = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "session_open": session_open,
            "intraday_return": intraday_return,
            "atr": atr,
            "sma": sma,
            "threshold": threshold,
            "stop_distance": stop_distance,
            "trend_up": trend_up,
            "hour_of_day": hour_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_umbral, atr_n, ma_n, stop_mult, hold_max):
    ind = indicators(df, k_umbral, atr_n, ma_n, stop_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    hour = ind["hour_of_day"].to_numpy()
    atr = ind["atr"].to_numpy()
    sma = ind["sma"].to_numpy()
    intraday_return = ind["intraday_return"].to_numpy()
    threshold = ind["threshold"].to_numpy()

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        h = hour[i]

        if in_position:
            bars_held += 1
            if np.isnan(atr[i]):
                hit_stop = False
            else:
                stop_price = entry_price - stop_mult * atr[i]
                hit_stop = close[i] < stop_price
            session_exit = h == HORA_SALIDA
            max_hold_reached = bars_held >= hold_max

            if hit_stop or session_exit or max_hold_reached:
                exits.iat[i] = True
                in_position = False
                entry_price = 0.0
                bars_held = 0
            continue

        if h == HORA_ENTRADA:
            if (
                not np.isnan(atr[i])
                and not np.isnan(sma[i])
                and not np.isnan(intraday_return[i])
                and not np.isnan(threshold[i])
            ):
                cond_drop = intraday_return[i] < -threshold[i]
                cond_trend = close[i] > sma[i]
                if cond_drop and cond_trend:
                    entries.iat[i] = True
                    in_position = True
                    entry_price = close[i]
                    bars_held = 0

    return entries, exits