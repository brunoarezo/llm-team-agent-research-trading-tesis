import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_bars": (8, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_window": (10, 50, "int"),
    "hold_bars": (3, 15, "int"),
    "atr_period": (5, 30, "int"),
}


def indicators(df, range_bars, vol_mult, vol_window, hold_bars, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo móvil de cierres (incluye la barra actual, sin mirar al futuro)
    rolling_max_close = close.rolling(window=range_bars, min_periods=range_bars).max()

    # True range y su media móvil (proxy de volatilidad de la barra)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    # Mediana de volumen de las vol_window barras PREVIAS (ventana cerrada,
    # excluye la barra actual mediante shift(1))
    vol_median = volume.shift(1).rolling(window=vol_window, min_periods=vol_window).median()
    vol_ratio = volume / vol_median

    # Mínimo de las 6 barras previas (para el stop de salida)
    min_low_6prev = low.shift(1).rolling(window=6, min_periods=6).min()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close"] = rolling_max_close
    out["breakout_distance"] = close - rolling_max_close  # 0 si el cierre es el máximo
    out["true_range"] = true_range
    out["atr"] = atr
    out["true_range_minus_atr"] = true_range - atr
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["min_low_6prev"] = min_low_6prev
    return out


def generate_signals(df, range_bars, vol_mult, vol_window, hold_bars, atr_period):
    close = df["close"]

    ind = indicators(df, range_bars, vol_mult, vol_window, hold_bars, atr_period)

    cond_breakout = close >= ind["rolling_max_close"]
    cond_volume = df["volume"] > (vol_mult * ind["vol_median"])
    cond_range_expansion = ind["true_range"] > ind["atr"]

    entries_raw = (cond_breakout & cond_volume & cond_range_expansion).fillna(False)

    stop_level_series = ind["min_low_6prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_raw_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    stop_arr = stop_level_series.to_numpy()

    in_position = False
    bars_held = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if not np.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iat[i] = True
                in_position = False

        if not in_position and entries_raw_arr[i] and not np.isnan(stop_arr[i]):
            entries.iat[i] = True
            in_position = True
            bars_held = 0
            stop_level = stop_arr[i]

    return entries, exits