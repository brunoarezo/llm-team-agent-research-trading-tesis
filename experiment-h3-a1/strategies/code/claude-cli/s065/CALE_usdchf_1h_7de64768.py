import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "umbral_ret": (0.3, 1.5, "float"),
    "atr_n": (10, 40, "int"),
    "hold_bars": (12, 60, "int"),
}


def _friday_cum_return(df):
    is_friday = df.index.dayofweek == 4
    day_key = df.index.normalize()

    # primer open de cada viernes (usando solo barras ya cerradas, sin mirar adelante)
    friday_open = df["open"].where(is_friday)
    first_open_per_day = friday_open.groupby(day_key).transform("first")

    cum_ret = (df["close"] / first_open_per_day) - 1.0
    cum_ret = cum_ret.where(is_friday)
    return cum_ret, is_friday


def _daily_atr(df, atr_n):
    # ATR diario aproximado calculado a partir de barras horarias agregadas por día,
    # usando solo información pasada (shift(1) sobre la serie diaria ya cerrada).
    day_key = df.index.normalize()
    daily_high = df["high"].groupby(day_key).transform("max")
    daily_low = df["low"].groupby(day_key).transform("min")
    daily_close = df["close"].groupby(day_key).transform("last")

    daily_df = pd.DataFrame({
        "high": daily_high,
        "low": daily_low,
        "close": daily_close,
    })
    daily_df = daily_df[~daily_df.index.normalize().duplicated(keep="last")]
    daily_df.index = daily_df.index.normalize()

    prev_close = daily_df["close"].shift(1)
    tr = pd.concat([
        daily_df["high"] - daily_df["low"],
        (daily_df["high"] - prev_close).abs(),
        (daily_df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Se desplaza un día para no usar el ATR del propio día en curso (evita mirar adelante).
    atr_daily_shifted = atr_daily.shift(1)

    atr_map = atr_daily_shifted.reindex(day_key.normalize()).values
    atr_series = pd.Series(atr_map, index=df.index)
    return atr_series


def indicators(df, hora_entrada, umbral_ret, atr_n, hold_bars):
    cum_ret, is_friday = _friday_cum_return(df)
    atr = _daily_atr(df, atr_n)

    hour = pd.Series(df.index.hour, index=df.index)
    after_cutoff = is_friday & (hour >= hora_entrada)

    ret_atr_ratio = cum_ret / atr.replace(0, np.nan)

    out = pd.DataFrame({
        "cum_ret_viernes": cum_ret,
        "atr_diario": atr,
        "ret_atr_ratio": ret_atr_ratio,
        "es_viernes": is_friday.astype(float),
        "despues_corte": after_cutoff.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, hora_entrada, umbral_ret, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, atr_n, hold_bars)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    despues_corte = ind["despues_corte"] > 0.5
    ratio = ind["ret_atr_ratio"]

    entry_condition = despues_corte & (ratio < -umbral_ret) & ratio.notna()

    n = len(df)
    idx = df.index
    close = df["close"].values

    in_position = False
    entry_price = None
    bars_since_entry = 0
    atr_ref = None

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)
    entry_cond_arr = entry_condition.values
    atr_arr = ind["atr_diario"].values

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            move = close[i] - entry_price
            take_profit = (atr_ref is not None and not math.isnan(atr_ref) and
                           move > umbral_ret * atr_ref)
            time_exit = bars_since_entry >= hold_bars

            if take_profit or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = None
                bars_since_entry = 0
                atr_ref = None
            continue

        if entry_cond_arr[i]:
            entries_arr[i] = True
            in_position = True
            entry_price = close[i]
            bars_since_entry = 0
            atr_ref = atr_arr[i]

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits