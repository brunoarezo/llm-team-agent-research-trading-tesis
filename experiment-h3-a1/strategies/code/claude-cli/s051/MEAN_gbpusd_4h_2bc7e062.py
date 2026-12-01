import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 150, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_n, k_banda, atr_n, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media y desviación móviles (solo pasado, min_periods evita ventanas incompletas)
    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - k_banda * std

    # ATR clásico (Wilder simplificado con media simple), sin usar información futura
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    dist_to_band = close - lower_band

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "atr": atr,
            "dist_to_band": dist_to_band,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, k_banda, atr_n, stop_atr, hold_max):
    ind = indicators(df, ma_n, k_banda, atr_n, stop_atr, hold_max)

    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    ma = ind["ma"].to_numpy()
    atr = ind["atr"].to_numpy()
    lower_band = ind["lower_band"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if np.isnan(ma[i]) or np.isnan(atr[i]) or np.isnan(lower_band[i]):
            continue

        if not in_position:
            # Cierre por debajo de la banda inferior y vela de absorción (cierre > apertura),
            # ambas condiciones usan únicamente datos de la barra i ya cerrada.
            if close[i] < lower_band[i] and close[i] > open_[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            cross_above_ma = close[i] > ma[i]
            stop_hit = close[i] <= entry_price - stop_atr * atr[i]
            time_exit = bars_in_trade >= hold_max

            if cross_above_ma or stop_hit or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits