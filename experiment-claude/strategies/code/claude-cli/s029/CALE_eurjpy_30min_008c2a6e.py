import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (12, 15, "int"),
    "exit_hour": (16, 19, "int"),
    "trend_filter": (30, 120, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "asia_start_hour": (2, 6, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, entry_hour, exit_hour, trend_filter, stop_atr, asia_start_hour):
    idx = df.index
    hour = idx.hour

    sma_trend = df["close"].rolling(trend_filter, min_periods=trend_filter).mean()
    atr14 = _atr(df, 14)

    # Retorno acumulado de la sesion asiatica hasta la barra actual:
    # log-return de close respecto al close de la primera barra >= asia_start_hour del mismo dia.
    day = idx.normalize()
    df_tmp = pd.DataFrame({"day": day, "hour": hour, "close": df["close"].values}, index=idx)

    is_asia_open_bar = df_tmp["hour"] == asia_start_hour
    # Para cada dia, el primer valor de close en la barra de apertura asiatica.
    asia_open_close = df_tmp["close"].where(is_asia_open_bar)
    asia_open_close_ffill = asia_open_close.groupby(df_tmp["day"]).ffill()

    asian_session_return = np.log(df["close"] / asia_open_close_ffill)
    asian_session_return = asian_session_return.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["sma_trend"] = sma_trend
    out["atr14"] = atr14
    out["asian_session_return"] = asian_session_return
    out["hour"] = hour
    out["is_business_day"] = idx.dayofweek < 5
    return out


def generate_signals(df, entry_hour, exit_hour, trend_filter, stop_atr, asia_start_hour):
    ind = indicators(df, entry_hour, exit_hour, trend_filter, stop_atr, asia_start_hour)

    hour = ind["hour"]
    is_business_day = ind["is_business_day"]
    above_trend = df["close"] > ind["sma_trend"]
    asian_negative = ind["asian_session_return"] < 0

    entry_bar = (hour == entry_hour) & is_business_day
    exit_bar = (hour == exit_hour) & is_business_day

    entries = entry_bar & asian_negative & above_trend
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_bar_arr = exit_bar.fillna(False).to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            # Stop de perdidas usando el ATR fijado al momento de entrada.
            if low[i] <= stop_price:
                exits_arr[i] = True
                in_position = False
            elif exit_bar_arr[i]:
                exits_arr[i] = True
                in_position = False
            continue

        if entries_arr[i]:
            atr_val = atr_arr[i]
            if np.isnan(atr_val):
                entries_arr[i] = False
                continue
            entry_price = close[i]
            stop_price = entry_price - stop_atr * atr_val
            in_position = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits