import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 60, "int"),      # dias historicos para la mediana/desv. tipica de la barra de apertura
    "v": (1.1, 4.0, "float"), # umbral de volumen: veces la mediana historica de esa barra
    "r": (0.3, 3.0, "float"), # umbral de retorno: veces la desviacion tipica historica de esa barra
    "s": (0.3, 3.0, "float"), # stop: multiplo del rango de la barra senal
}


def indicators(df, n, v, r, s):
    day = pd.Series(df.index.date, index=df.index)

    # Posicion de cada barra dentro de su dia (0 = barra que cubre la apertura de efectivo)
    pos_in_day = df.groupby(day).cumcount()
    is_open_bar = pos_in_day == 0

    # Apertura de efectivo del dia, conocida desde la propia barra 0 en adelante (no hay fuga)
    day_open_price = df.groupby(day)["open"].transform("first")

    bar_return = (df["close"] - df["open"]) / df["open"]

    min_p = max(3, n // 4)

    open_volume = df["volume"].where(is_open_bar)
    open_return = bar_return.where(is_open_bar)

    vol_open_vals = open_volume.dropna()
    ret_open_vals = open_return.dropna()

    # Estadisticos historicos de la propia barra de apertura, excluyendo la barra actual (shift(1))
    median_vol_hist = vol_open_vals.rolling(window=n, min_periods=min_p).median().shift(1)
    mean_ret_hist = ret_open_vals.rolling(window=n, min_periods=min_p).mean().shift(1)
    std_ret_hist = ret_open_vals.rolling(window=n, min_periods=min_p).std().shift(1)

    median_vol_full = median_vol_hist.reindex(df.index)
    mean_ret_full = mean_ret_hist.reindex(df.index)
    std_ret_full = std_ret_hist.reindex(df.index)

    volume_ratio = df["volume"] / median_vol_full
    return_z = (bar_return - mean_ret_full) / std_ret_full

    valid = median_vol_full.notna() & std_ret_full.notna() & (std_ret_full > 0)
    signal_raw = is_open_bar & valid & (volume_ratio > v) & (return_z < -r)

    out = pd.DataFrame(index=df.index)
    out["pos_in_day"] = pos_in_day.astype(float)
    out["day_open_price"] = day_open_price
    out["bar_return"] = bar_return
    out["volume_ratio"] = volume_ratio
    out["return_z"] = return_z
    out["signal_raw"] = signal_raw.astype(float)
    return out


def generate_signals(df, n, v, r, s):
    ind = indicators(df, n, v, r, s)

    pos_in_day = ind["pos_in_day"].astype(int).values
    day_open_price = ind["day_open_price"].values
    sig_raw = ind["signal_raw"].astype(bool).values

    open_p = df["open"].values
    close_p = df["close"].values
    low_p = df["low"].values
    high_p = df["high"].values

    day = pd.Series(df.index.date, index=df.index).values

    n_rows = len(df)
    entries = np.zeros(n_rows, dtype=bool)
    exits = np.zeros(n_rows, dtype=bool)

    in_position = False
    entry_day = None
    stop_price = 0.0
    entry_day_open = 0.0

    for i in range(n_rows):
        if in_position:
            hit_stop = low_p[i] <= stop_price
            recovered = close_p[i] >= entry_day_open
            time_exit = pos_in_day[i] >= 5  # barra que cubre el mediodia (09:30 + 5*30min = 12:00)
            day_changed = day[i] != entry_day
            if hit_stop or recovered or time_exit or day_changed:
                exits[i] = True
                in_position = False
        else:
            # Entrada en la apertura de la barra siguiente a la barra senal (pos_in_day == 1)
            if i >= 1 and sig_raw[i - 1] and pos_in_day[i] == 1:
                entries[i] = True
                in_position = True
                entry_price = open_p[i]
                sbar_range = high_p[i - 1] - low_p[i - 1]
                stop_price = entry_price - s * sbar_range
                entry_day_open = day_open_price[i]
                entry_day = day[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s