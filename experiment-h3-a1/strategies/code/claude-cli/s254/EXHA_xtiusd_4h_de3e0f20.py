import pandas as pd
import numpy as np

PARAM_SPACE = {
    "M": (5, 30, "int"),          # ventana del tramo bajista (barras 4h)
    "drop_atr": (0.5, 4.0, "float"),   # caida minima exigida, en multiplos de ATR14
    "tick_ratio": (0.3, 0.9, "float"), # contraccion de actividad exigida vs pico del tramo
    "stop_atr": (0.5, 3.0, "float"),   # margen bajo el minimo de capitulacion para invalidar
    "hold_max": (5, 40, "int"),        # barras maximas en posicion
}


def indicators(df, M, drop_atr, tick_ratio, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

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

    price_change_M = close - close.shift(M)          # tramo bajista medido en precio
    drop_threshold = -drop_atr * atr14                # umbral de caida (negativo)

    peak_volume = volume.shift(1).rolling(M).max()    # pico de actividad del tramo t-M..t-1
    volume_ratio = volume / peak_volume                # contraccion de actividad

    reversal_strength = (close - low) - (high - close)  # >0 si cierra lejos del minimo
    higher_close = close - prev_close                   # >0 si close[t] > close[t-1]

    stop_level = low - stop_atr * atr14                 # nivel de invalidacion
    recovery_target = close.shift(M)                    # nivel de recuperacion del tramo

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "price_change_M": price_change_M,
            "drop_threshold": drop_threshold,
            "peak_volume": peak_volume,
            "volume_ratio": volume_ratio,
            "reversal_strength": reversal_strength,
            "higher_close": higher_close,
            "stop_level": stop_level,
            "recovery_target": recovery_target,
        },
        index=df.index,
    )
    return out


def generate_signals(df, M, drop_atr, tick_ratio, stop_atr, hold_max):
    ind = indicators(df, M, drop_atr, tick_ratio, stop_atr, hold_max)

    cond_a = ind["price_change_M"] < ind["drop_threshold"]
    cond_b = df["volume"] < (tick_ratio * ind["peak_volume"])
    cond_c = (ind["higher_close"] > 0) | (ind["reversal_strength"] > 0)

    signal_t = (cond_a & cond_b & cond_c).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    atr = ind["atr14"].to_numpy()
    low = df["low"].to_numpy()
    recovery_target_arr = ind["recovery_target"].to_numpy()
    stop_level_arr = ind["stop_level"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    recovery_target = np.nan
    stop_level = np.nan

    for i in range(1, n):
        if not in_position:
            t = i - 1
            if signal_t[t] and not np.isnan(atr[t]):
                entries[i] = True
                in_position = True
                bars_held = 0
                # niveles fijados en la barra de senal t, no se recalculan despues
                recovery_target = close[t]
                stop_level = stop_level_arr[t]
        else:
            bars_held += 1
            if (
                close[i] >= recovery_target
                or close[i] < stop_level
                or bars_held >= hold_max
            ):
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s