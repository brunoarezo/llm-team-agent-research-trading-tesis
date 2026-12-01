import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (10, 60, "int"),        # ventana para medias de volumen y rango
    "tend_n": (20, 120, "int"),      # ventana de la media de tendencia
    "tics_umbral": (1.0, 2.0, "float"),   # ratio de volumen mínimo (actividad)
    "rango_umbral": (0.4, 1.3, "float"),  # ratio de rango máximo (contención)
    "hold_max": (5, 40, "int"),      # barras máximas en posición
}


def indicators(df, act_n, tend_n, tics_umbral, rango_umbral, hold_max):
    volume = df["volume"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_bar = high - low

    vol_ma = volume.rolling(act_n, min_periods=act_n).mean()
    range_ma = range_bar.rolling(act_n, min_periods=act_n).mean()

    vol_ratio = volume / vol_ma
    range_ratio = range_bar / range_ma

    # posición del cierre dentro del rango de la barra, con guarda ante rango cero
    close_pos = (close - low) / range_bar.replace(0.0, np.nan)

    trend_ma = close.rolling(tend_n, min_periods=tend_n).mean()

    out = pd.DataFrame(
        {
            "vol_ratio": vol_ratio,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "trend_ma": trend_ma,
            "range_bar": range_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, act_n, tend_n, tics_umbral, rango_umbral, hold_max):
    ind = indicators(df, act_n, tend_n, tics_umbral, rango_umbral, hold_max)

    vol_ratio = ind["vol_ratio"]
    range_ratio = ind["range_ratio"]
    trend_ma = ind["trend_ma"]

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # mucha actividad (tics/volumen) sin expansión de rango
    cond_tics = vol_ratio > tics_umbral
    cond_rango = range_ratio < rango_umbral

    # cierre en el tercio superior de su propio rango (sin dividir, evita 0/0)
    cond_close_upper = close > (low + 0.66 * (high - low))

    # filtro de deriva: solo del lado alcista de la tendencia
    cond_trend = close > trend_ma

    raw_signal = (cond_tics & cond_rango & cond_close_upper & cond_trend).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    signal_arr = raw_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    signal_low = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            invalidated = close_arr[i] < signal_low
            time_up = bars_held >= hold_max
            if invalidated or time_up:
                exits_arr[i] = True
                in_position = False
        else:
            if signal_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                signal_low = low_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits