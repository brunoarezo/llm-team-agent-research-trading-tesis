import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "salida_n": (5, 40, "int"),
    "atr_n": (7, 28, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, donchian_n, salida_n, atr_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de los high de las donchian_n barras anteriores (excluye la actual)
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Mediana de volumen de tics de las donchian_n barras anteriores (excluye la actual)
    volume_median = volume.rolling(window=donchian_n, min_periods=donchian_n).median().shift(1)

    # Canal de salida: mínimo de los low de las salida_n barras anteriores (excluye la actual)
    salida_low = low.rolling(window=salida_n, min_periods=salida_n).min().shift(1)

    # ATR clásico (solo usa datos hasta la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["volume_median"] = volume_median
    out["salida_low"] = salida_low
    out["atr"] = atr
    return out


def generate_signals(df, donchian_n, salida_n, atr_n, stop_atr):
    ind = indicators(df, donchian_n, salida_n, atr_n, stop_atr)

    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()
    donchian_high = ind["donchian_high"].to_numpy()
    volume_median = ind["volume_median"].to_numpy()
    salida_low = ind["salida_low"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    # Arreglos propios y escribibles: evita mutar vistas de solo lectura de pandas
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            cond_breakout = (
                not np.isnan(donchian_high[i])
                and not np.isnan(volume_median[i])
                and close[i] > donchian_high[i]
                and volume[i] > volume_median[i]
            )
            if cond_breakout:
                entries[i] = True
                in_position = True
                if not np.isnan(atr[i]):
                    stop_level = close[i] - stop_atr * atr[i]
                else:
                    stop_level = -np.inf
        else:
            cond_canal = (not np.isnan(salida_low[i])) and close[i] < salida_low[i]
            cond_stop = close[i] < stop_level
            if cond_canal or cond_stop:
                exits[i] = True
                in_position = False
                stop_level = np.nan

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas