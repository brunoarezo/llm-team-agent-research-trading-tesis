import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_exp": (1.0, 3.0, "float"),     # multiplicador de expansión de rango vs media de rangos previos
    "n_atr": (5, 30, "int"),          # ventana (barras) para la media de rango previo
    "k_band": (0.5, 3.0, "float"),    # nº de desviaciones para la banda inferior de close
    "n_ma": (10, 50, "int"),          # ventana para media/desv de close
    "hold_max": (3, 30, "int"),       # nº máximo de barras en posición
}


def indicators(df, k_exp, n_atr, k_band, n_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    opn = df["open"]

    rng = high - low
    # media del rango de las n_atr barras PREVIAS (excluye la barra actual)
    avg_range = rng.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    close_mean = close.rolling(window=n_ma, min_periods=n_ma).mean()
    close_std = close.rolling(window=n_ma, min_periods=n_ma).std()
    lower_band = close_mean - k_band * close_std

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_range
    out["close_mean"] = close_mean
    out["close_std"] = close_std
    out["lower_band"] = lower_band
    out["bearish_bar"] = (close < opn).astype(float)
    return out


def generate_signals(df, k_exp, n_atr, k_band, n_ma, hold_max):
    ind = indicators(df, k_exp, n_atr, k_band, n_ma, hold_max)

    raw_entry = (
        (ind["range"] > k_exp * ind["avg_range"])
        & (df["close"] < df["open"])
        & (df["close"] < ind["lower_band"])
    ).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    mean = ind["close_mean"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            mean_exit = (not np.isnan(mean[i])) and (close[i] > mean[i])
            time_exit = bars_in_position >= hold_max
            if mean_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits