import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 80, "int"),
    "break_n": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, ma_fast, ma_slow, break_n, vol_mult, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    # Máximo de ruptura sobre barras cerradas anteriores (excluye la barra actual)
    breakout_level = high.rolling(break_n).max().shift(1)

    # Actividad de tics: volumen actual vs. media de volumen de las ma_slow barras anteriores
    avg_volume = volume.rolling(ma_slow).mean().shift(1)
    vol_ratio = volume / avg_volume

    # ATR(14) clásico, usando barras cerradas
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["breakout_level"] = breakout_level
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["trend_up"] = fast_ma > slow_ma
    return out


def generate_signals(df, ma_fast, ma_slow, break_n, vol_mult, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_fast, ma_slow, break_n, vol_mult, stop_atr)

    trend_up = ind["trend_up"].fillna(False)
    breakout = close > ind["breakout_level"]
    vol_expansion = ind["vol_ratio"] > vol_mult

    entries = (trend_up & breakout & vol_expansion).fillna(False)

    # Salida por cruce a la baja de la media rápida
    exit_ma_cross = close < ind["fast_ma"]

    # Salida por stop en ATR desde el máximo alcanzado tras la entrada.
    # Se calcula de forma vectorizada usando el máximo acumulado desde la
    # última entrada, sin usar información futura (todo con valores ya
    # conocidos en la barra actual).
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    in_position = False
    running_max = -np.inf
    exit_stop_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            running_max = close_arr[i]
        elif in_position:
            if close_arr[i] > running_max:
                running_max = close_arr[i]
            atr_val = atr_arr[i]
            if not np.isnan(atr_val) and close_arr[i] <= running_max - stop_atr * atr_val:
                exit_stop_arr[i] = True
                in_position = False
            elif exit_ma_cross.iloc[i]:
                in_position = False

    exit_stop = pd.Series(exit_stop_arr, index=df.index)
    exits = (exit_ma_cross | exit_stop).fillna(False)

    return entries, exits