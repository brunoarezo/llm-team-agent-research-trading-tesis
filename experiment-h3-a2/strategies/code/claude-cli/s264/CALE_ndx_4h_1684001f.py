import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes: día de la semana en el que se busca reconstituir cobertura
    "n_lookback": (3, 15, "int"),   # barras 4h previas usadas para medir debilidad y rango reciente
    "k_vol": (0.8, 2.5, "float"),   # múltiplo de rango largo que debe superar el rango reciente (filtro de "movimiento real")
    "hold_bars": (2, 10, "int"),    # barras 4h máximas en posición (~1 día de negociación)
    "k_obj": (0.5, 3.0, "float"),   # múltiplo del rango reciente usado como objetivo de salida anticipada
}


def indicators(df, dia_entrada, n_lookback, k_vol, hold_bars, k_obj):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    # rango medio reciente (n_lookback barras) y rango medio de referencia (4x más largo)
    avg_range_short = rng.rolling(n_lookback, min_periods=n_lookback).mean()
    avg_range_long = rng.rolling(4 * n_lookback, min_periods=4 * n_lookback).mean()

    # retorno acumulado de las n_lookback barras previas hasta la barra actual (shift positivo = pasado)
    cum_return = close / close.shift(n_lookback) - 1.0

    vol_ratio = avg_range_short / avg_range_long.replace(0.0, np.nan)

    # La rejilla horaria de las barras 4h es fija y conocida de antemano (no depende de precios
    # futuros): identificamos la última barra de la sesión diaria por la hora máxima que aparece
    # en la rejilla del propio timeframe, no observando barras posteriores de precio.
    hour_max = int(df.index.hour.max())
    is_last_bar_of_day = (df.index.hour == hour_max).astype(int)
    is_target_dow = (df.index.dayofweek == dia_entrada).astype(int)

    target_range = k_obj * avg_range_short

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range_short": avg_range_short,
            "avg_range_long": avg_range_long,
            "cum_return": cum_return,
            "vol_ratio": vol_ratio,
            "is_last_bar_of_day": is_last_bar_of_day,
            "is_target_dow": is_target_dow,
            "target_range": target_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, n_lookback, k_vol, hold_bars, k_obj):
    ind = indicators(df, dia_entrada, n_lookback, k_vol, hold_bars, k_obj)

    entry_cond = (
        (ind["is_last_bar_of_day"] == 1)
        & (ind["is_target_dow"] == 1)
        & (ind["cum_return"] < 0.0)
        & (ind["vol_ratio"] > k_vol)
    ).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    target_range = ind["target_range"].to_numpy()
    entry_arr = entry_cond.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    target_ret = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ret = close[i] / entry_price - 1.0
            hit_target = (not np.isnan(target_ret)) and (ret > target_ret)
            time_out = bars_held >= hold_bars
            if hit_target or time_out:
                exits[i] = True
                in_position = False

        if (not in_position) and entry_arr[i] and not np.isnan(target_range[i]) and close[i] != 0:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_idx = i
            target_ret = target_range[i] / entry_price

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits