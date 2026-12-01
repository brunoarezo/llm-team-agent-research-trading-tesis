import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ma_n, k, hold_max):
    # hold_max no interviene en los indicadores continuos: solo gobierna la
    # salida por tiempo máximo en generate_signals.
    close = df["close"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = sma - k * std
    distance_to_band = close - lower_band

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["distance_to_band"] = distance_to_band
    return out


def generate_signals(df, ma_n, k, hold_max):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = sma - k * std

    # Todo referenciado a la barra anterior para el disparo de entrada:
    # el desplazamiento extremo se detecta con la barra ya cerrada,
    # y la confirmación de reingreso exige que la barra actual cierre
    # por encima de ese cierre previo y de su propia apertura.
    prev_close = close.shift(1)
    prev_lower_band = lower_band.shift(1)
    prev_low = low.shift(1)  # mínimo de la barra de desplazamiento -> stop estructural

    entry_signal = (
        (prev_close < prev_lower_band)
        & (close > prev_close)
        & (close > open_)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_vals = sma.to_numpy()
    close_vals = close.to_numpy()
    entry_vals = entry_signal.to_numpy()
    disp_low_vals = prev_low.to_numpy()

    in_position = False
    bars_held = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            sma_i = sma_vals[i]
            if not np.isnan(sma_i) and close_vals[i] >= sma_i:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not np.isnan(stop_level) and close_vals[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                stop_level = np.nan
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                stop_level = disp_low_vals[i]

    return entries, exits