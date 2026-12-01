import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (15, 40, "int"),
    "ma_largo": (30, 150, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "salida_n": (5, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, donchian_n, ma_largo, vol_mult, salida_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    donchian_high_prev = high.rolling(donchian_n).max().shift(1)
    donchian_low_exit_prev = low.rolling(salida_n).min().shift(1)

    ma_larga = close.rolling(ma_largo).mean()

    vol_media_50 = volume.rolling(50).mean()
    vol_ratio = volume / vol_media_50

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["ma_larga"] = ma_larga
    out["vol_ratio"] = vol_ratio
    out["atr14"] = atr14
    out["close"] = close
    return out


def generate_signals(df, donchian_n, ma_largo, vol_mult, salida_n, stop_atr):
    ind = indicators(df, donchian_n, ma_largo, vol_mult, salida_n, stop_atr)
    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    regimen_acumulacion = close > ind["ma_larga"]
    participacion = ind["vol_ratio"] > vol_mult

    entries = (breakout & regimen_acumulacion & participacion).fillna(False)

    trailing_exit = (close < ind["donchian_low_exit_prev"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    trailing_exit_arr = trailing_exit.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0
    hold_max = donchian_n * 3  # límite temporal ligado a la propia escala de ruptura

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            hit_trailing = trailing_exit_arr[i]
            hit_stop = close_arr[i] < stop_level
            hit_time = bars_in_trade >= hold_max

            if hit_trailing or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits