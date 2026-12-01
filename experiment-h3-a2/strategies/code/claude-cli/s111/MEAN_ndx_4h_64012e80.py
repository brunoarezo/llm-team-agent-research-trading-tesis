import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),        # periodo de la media que define la tendencia larga en 4h
    "banda_n": (10, 50, "int"),      # periodo de la banda de retroceso (media y volatilidad)
    "k_sd": (1.0, 3.0, "float"),     # nº de desviaciones típicas para la banda inferior
    "hold_max": (3, 30, "int"),      # barras máximas en posición antes de salir por tiempo
    "stop_mult": (0.5, 2.5, "float"),# múltiplo del rango de la barra de entrada para el stop
}


def indicators(df, ma_n, banda_n, k_sd, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Tendencia estructural larga: media simple sobre ma_n barras cerradas.
    trend_ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Banda de retroceso: media y volatilidad de retornos sobre banda_n barras,
    # escalada al precio multiplicando por el nivel medio de la banda.
    band_ma = close.rolling(window=banda_n, min_periods=banda_n).mean()
    ret = close.pct_change()
    band_vol = ret.rolling(window=banda_n, min_periods=banda_n).std()
    lower_band = band_ma - k_sd * band_vol * band_ma

    distance_to_band = close - lower_band

    # Nivel de stop indicativo por barra (informativo; el stop real de una
    # posición se ancla en la barra de entrada dentro de generate_signals).
    potential_stop = low - stop_mult * (high - low)

    # hold_max no genera una serie continua propia (es un contador de barras
    # en posición); se expone como columna constante para trazabilidad.
    hold_max_col = pd.Series(hold_max, index=df.index, dtype="float64")

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "band_ma": band_ma,
            "band_vol": band_vol,
            "lower_band": lower_band,
            "distance_to_band": distance_to_band,
            "potential_stop": potential_stop,
            "hold_max": hold_max_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, banda_n, k_sd, hold_max, stop_mult):
    ind = indicators(df, ma_n, banda_n, k_sd, hold_max, stop_mult)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    trend_ma = ind["trend_ma"]
    band_ma = ind["band_ma"]
    lower_band = ind["lower_band"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    stop_level = np.nan

    for i in range(n):
        c = close.iloc[i]
        o = open_.iloc[i]

        if not in_position:
            tma = trend_ma.iloc[i]
            lb = lower_band.iloc[i]

            cond_trend = (not np.isnan(tma)) and (c > tma)
            cond_pullback = (not np.isnan(lb)) and (c < lb)
            cond_confirm = c > o

            if cond_trend and cond_pullback and cond_confirm:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_low = low.iloc[i]
                entry_range = high.iloc[i] - low.iloc[i]
                stop_level = entry_low - stop_mult * entry_range
        else:
            bars_held += 1
            bma = band_ma.iloc[i]

            cond_meanrevert = (not np.isnan(bma)) and (c > bma)
            cond_timeout = bars_held >= hold_max
            cond_stop = c < stop_level

            if cond_meanrevert or cond_timeout or cond_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits