import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (12, 18, "int"),   # hora (del índice) que marca el cierre de la sesión de contado de Tokio
    "open_hour": (6, 12, "int"),     # hora (del índice) que marca la apertura de la siguiente sesión
    "vol_n": (5, 30, "int"),         # ventana de barras para la volatilidad realizada
    "vol_pct": (0.3, 0.9, "float"),  # percentil de volatilidad histórica por debajo del cual se permite entrar
    "hold_bars": (8, 30, "int"),     # nº máximo de barras a mantener la posición si la sesión no abre a tiempo
}


def indicators(df, close_hour, open_hour, vol_n, vol_pct, hold_bars):
    close = df["close"]

    log_return = np.log(close / close.shift(1))

    # Volatilidad realizada de las últimas vol_n barras (solo datos pasados/actuales)
    realized_vol = log_return.rolling(window=vol_n, min_periods=vol_n).std()

    # Umbral: percentil vol_pct de la volatilidad realizada dentro de una ventana
    # histórica más larga (múltiplo fijo de vol_n, no es un parámetro adicional).
    lookback = max(vol_n * 10, vol_n + 1)
    min_hist = max(vol_n * 5, vol_n)
    vol_threshold = realized_vol.rolling(window=lookback, min_periods=min_hist).quantile(vol_pct)

    out = pd.DataFrame(index=df.index)
    out["log_return"] = log_return
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["hour"] = df.index.hour
    return out


def generate_signals(df, close_hour, open_hour, vol_n, vol_pct, hold_bars):
    ind = indicators(df, close_hour, open_hour, vol_n, vol_pct, hold_bars)

    hour = ind["hour"]
    vol_ok = (ind["realized_vol"] <= ind["vol_threshold"]).fillna(False)

    entry_condition = (hour == close_hour) & vol_ok
    exit_time_condition = (hour == open_hour)

    n = len(df)
    entry_cond_arr = entry_condition.to_numpy()
    exit_time_arr = exit_time_condition.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_time_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits