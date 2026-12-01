import pandas as pd
import numpy as np

PARAM_SPACE = {
    "K": (10, 60, "int"),              # ventana (en barras de 30min) para localizar el pico de actividad de tics
    "mult": (1.0, 3.0, "float"),       # rango de la barra pico vs rango medio de la ventana
    "min_vol_ratio": (1.0, 4.0, "float"),  # volumen de tics de la barra pico vs volumen medio de la ventana
    "hold_bars": (2, 20, "int"),       # barras máximas en posición
}


def indicators(df, K, mult, min_vol_ratio, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    vol = df["volume"]

    bar_range = high - low

    # Media de rango y de volumen de la ventana de K barras (incluye la barra actual, solo pasado/presente)
    roll_range_mean = bar_range.rolling(K, min_periods=K).mean()
    roll_vol_mean = vol.rolling(K, min_periods=K).mean()

    # Máximo volumen de las (K-1) barras ANTERIORES a la actual (excluye la barra actual, sin fuga de futuro)
    prior_max_vol = vol.shift(1).rolling(K - 1, min_periods=K - 1).max()

    range_ratio = bar_range / roll_range_mean
    volume_ratio = vol / roll_vol_mean
    closed_up = (close > open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["rolling_mean_range"] = roll_range_mean
    out["range_ratio"] = range_ratio
    out["rolling_mean_volume"] = roll_vol_mean
    out["prior_window_max_volume"] = prior_max_vol
    out["volume_ratio"] = volume_ratio
    out["closed_up"] = closed_up
    return out


def generate_signals(df, K, mult, min_vol_ratio, hold_bars):
    ind = indicators(df, K, mult, min_vol_ratio, hold_bars)
    vol = df["volume"]

    valid_window = ind["rolling_mean_range"].notna() & ind["prior_window_max_volume"].notna()

    # Barra de máxima actividad de tics del tramo: cierra al alza, rango expandido
    # y volumen de tics superior a TODAS las demás barras de la ventana.
    peak_flag = (
        valid_window
        & (ind["closed_up"] > 0)
        & (ind["range_ratio"] > mult)
        & (vol > ind["prior_window_max_volume"])
        & (ind["volume_ratio"] > min_vol_ratio)
    ).fillna(False)

    # Entrada en el cierre de la barra siguiente a la barra pico
    entries_raw = peak_flag.shift(1).fillna(False).astype(bool)

    # Máximo una entrada por día natural (se queda solo con la primera señal del día)
    day_ids = pd.Series(df.index.normalize(), index=df.index)
    entries_final = entries_raw & (entries_raw.groupby(day_ids).cumsum() == 1)

    n = len(df)
    low_arr = df["low"].values
    close_arr = df["close"].values
    entries_arr = entries_final.values

    exits_arr = np.zeros(n, dtype=bool)

    in_trade = False
    peak_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_trade:
            bars_held += 1
            if close_arr[i] < peak_low or bars_held >= hold_bars:
                exits_arr[i] = True
                in_trade = False

        if not in_trade and entries_arr[i]:
            # La barra pico es la anterior a la de entrada
            if i - 1 >= 0:
                peak_low = low_arr[i - 1]
                in_trade = True
                bars_held = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index).fillna(False).astype(bool)
    exits = pd.Series(exits_arr, index=df.index).fillna(False).astype(bool)

    return entries, exits