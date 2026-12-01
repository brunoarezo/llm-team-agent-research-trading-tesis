import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (20, 60, "int"),
    "n_vol": (10, 40, "int"),
    "mult": (1.1, 2.5, "float"),
    "n_filtro": (20, 100, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_rango, n_vol, mult, n_filtro, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo de los high de las n_rango barras cerradas anteriores (excluye la actual)
    rolling_high_prev = high.shift(1).rolling(window=n_rango, min_periods=n_rango).max()

    # Mínimo de los low de las últimas n_rango/2 barras cerradas anteriores (para salida)
    n_rango_half = max(1, n_rango // 2)
    rolling_low_prev = low.shift(1).rolling(window=n_rango_half, min_periods=n_rango_half).min()

    # Media de volumen de tics de las últimas n_vol barras (excluye la actual)
    vol_mean_prev = volume.shift(1).rolling(window=n_vol, min_periods=n_vol).mean()
    vol_ratio = volume / vol_mean_prev

    # Filtro de tendencia: SMA de close
    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high_prev"] = rolling_high_prev
    out["rolling_low_prev"] = rolling_low_prev
    out["vol_mean_prev"] = vol_mean_prev
    out["vol_ratio"] = vol_ratio
    out["sma_filtro"] = sma_filtro
    out["close"] = close
    return out


def generate_signals(df, n_rango, n_vol, mult, n_filtro, hold_max):
    ind = indicators(df, n_rango, n_vol, mult, n_filtro, hold_max)
    close = df["close"]

    breakout_cond = close > ind["rolling_high_prev"]
    vol_cond = ind["vol_ratio"] > mult
    trend_cond = close > ind["sma_filtro"]

    entries = breakout_cond & vol_cond & trend_cond
    entries = entries.fillna(False)

    exit_range_cond = close < ind["rolling_low_prev"]
    exit_range_cond = exit_range_cond.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_range_arr = exit_range_cond.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_range_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits