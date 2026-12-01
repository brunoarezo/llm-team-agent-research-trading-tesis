import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "vol_n": (10, 40, "int"),
    "mom_n": (5, 30, "int"),
    "exit_n": (5, 20, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, donchian_n, vol_n, mom_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Máximo de los `donchian_n` cierres previos, excluyendo la barra actual
    donchian_high = close.shift(1).rolling(donchian_n).max()

    # Mediana de volumen de las `vol_n` barras previas (excluyendo la actual)
    vol_median = volume.shift(1).rolling(vol_n).median()

    # Momentum: cierre actual vs cierre hace `mom_n` barras
    momentum = close - close.shift(mom_n)

    # Mínimo de los `exit_n` cierres previos, excluyendo la barra actual (Donchian de salida)
    exit_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["vol_median"] = vol_median
    out["momentum"] = momentum
    out["exit_low"] = exit_low
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, donchian_n, vol_n, mom_n, exit_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_high = close.shift(1).rolling(donchian_n).max()
    vol_median = volume.shift(1).rolling(vol_n).median()
    momentum = close - close.shift(mom_n)
    exit_low = close.shift(1).rolling(exit_n).min()

    donchian_high_prev = donchian_high.shift(1)
    vol_median_prev = vol_median.shift(1)

    close_prev = close.shift(1)
    volume_prev = volume.shift(1)

    # Condición 1: dos cierres consecutivos de ruptura
    breakout_t = close > donchian_high
    breakout_t_minus_1 = close_prev > donchian_high_prev
    cond_breakout = breakout_t & breakout_t_minus_1

    # Condición 2: expansión de actividad sostenida en ambas barras
    cond_volume = (volume > vol_median) & (volume_prev > vol_median_prev)

    # Condición 3: el tramo de fondo acompaña
    cond_momentum = momentum > 0

    entries = cond_breakout & cond_volume & cond_momentum
    entries = entries.fillna(False)

    # Salida: cierre por debajo del mínimo de los `exit_n` cierres previos
    exit_signal = (close < exit_low).fillna(False)

    # Salida por tiempo máximo en posición, simulando el estado de la posición
    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            time_exit = bars_in_trade >= hold_max
            if exit_signal_arr[i] or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits