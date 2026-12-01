import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_rango": (1.2, 3.5, "float"),
    "atr_n": (5, 30, "int"),
    "frac_vol": (0.2, 0.8, "float"),
    "ma_largo": (20, 100, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, mult_rango, atr_n, frac_vol, ma_largo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rng = high - low
    prev_close_full = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_full).abs(),
            (low - prev_close_full).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango real de las últimas atr_n barras, calculada SIN incluir
    # la barra de expansión (shift(1)) ni la barra actual, para no sesgar el
    # umbral con el propio evento que se está detectando.
    atr_avg_all = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_avg_prev = atr_avg_all.shift(2)

    # Datos de la barra anterior (barra de expansión), alineados a la barra
    # actual mediante shift(1): ya cerrada, sin uso de información futura.
    prev_rng = rng.shift(1)
    prev_open = open_.shift(1)
    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    prev_bearish = (prev_close < prev_open).astype(float)
    prev_range_safe = (prev_high - prev_low).replace(0, np.nan)
    prev_close_pos = (prev_close - prev_low) / prev_range_safe  # 0=min, 1=max

    vol_prev = volume.shift(1)
    vol_ratio = volume / vol_prev.replace(0, np.nan)

    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    target_mid = (prev_high + prev_low) / 2.0
    stop_level = prev_low

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["tr"] = tr
    out["atr_avg_prev"] = atr_avg_prev
    out["prev_rng"] = prev_rng
    out["prev_bearish"] = prev_bearish
    out["prev_close_pos"] = prev_close_pos
    out["vol_ratio"] = vol_ratio
    out["sma_largo"] = sma_largo
    out["target_mid"] = target_mid
    out["stop_level"] = stop_level
    return out


def generate_signals(df, mult_rango, atr_n, frac_vol, ma_largo, hold_max):
    ind = indicators(df, mult_rango, atr_n, frac_vol, ma_largo, hold_max)

    cond_expansion = ind["prev_rng"] > (mult_rango * ind["atr_avg_prev"])
    cond_bearish_low_close = (ind["prev_bearish"] > 0.5) & (
        ind["prev_close_pos"] <= 0.25
    )
    cond_vol_collapse = ind["vol_ratio"] < frac_vol
    cond_above_ma = df["close"] > ind["sma_largo"]

    entries = (
        cond_expansion
        & cond_bearish_low_close
        & cond_vol_collapse
        & cond_above_ma
    ).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()
    target_arr = ind["target_mid"].to_numpy()
    stop_arr = ind["stop_level"].to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    target = np.nan
    stop = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = close[i] >= target
            hit_stop = close[i] < stop
            timeout = bars_held >= hold_max
            if hit_target or hit_stop or timeout:
                exits[i] = True
                in_position = False
                target = np.nan
                stop = np.nan
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0
                target = target_arr[i]
                stop = stop_arr[i]

    exits = pd.Series(exits, index=df.index)

    return entries, exits