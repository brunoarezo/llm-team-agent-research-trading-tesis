import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (48, 144, "int"),        # barras de 15min usadas como ventana de referencia (centro ~96 = 24h)
    "vol_mult": (1.5, 4.5, "float"),     # múltiplo de la mediana de volumen de tics para considerar "extremo"
    "ret_std_mult": (0.5, 2.5, "float"), # múltiplo de desviaciones típicas de retorno para el shock negativo
    "hold_bars": (4, 12, "int"),         # barras máximas en posición antes de salir por tiempo
    "stop_mult": (1.0, 3.0, "float"),    # múltiplo del rango de la barra de entrada para el stop
}


def indicators(df, lookback, vol_mult, ret_std_mult, hold_bars, stop_mult):
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()

    # Estadísticos de referencia calculados SOLO con información pasada:
    # rolling() usa una ventana que termina en la barra actual, y el shift(1)
    # adicional desplaza ese resultado una barra hacia adelante, de modo que
    # en la barra i solo se usan datos hasta la barra i-1 (nunca la propia
    # barra i, evitando distorsión por autorreferencia y cualquier lookahead).
    median_volume = volume.rolling(lookback, min_periods=lookback).median().shift(1)
    std_return = returns.rolling(lookback, min_periods=lookback).std().shift(1)

    volume_ratio = volume / median_volume
    std_return_safe = std_return.replace(0.0, np.nan)
    return_zscore = returns / std_return_safe

    ind = pd.DataFrame(
        {
            "returns": returns,
            "median_volume": median_volume,
            "volume_ratio": volume_ratio,
            "std_return": std_return,
            "return_zscore": return_zscore,
        },
        index=df.index,
    )
    return ind


def generate_signals(df, lookback, vol_mult, ret_std_mult, hold_bars, stop_mult):
    ind = indicators(df, lookback, vol_mult, ret_std_mult, hold_bars, stop_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Ventanas de exclusión: 12:30-13:00 UTC y 18:00-18:30 UTC
    time_val = df.index.hour * 60 + df.index.minute
    blackout = ((time_val >= 12 * 60 + 30) & (time_val <= 13 * 60)) | (
        (time_val >= 18 * 60) & (time_val <= 18 * 60 + 30)
    )

    raw_signal = (
        (ind["volume_ratio"] > vol_mult)
        & (ind["returns"] < 0)
        & (ind["return_zscore"] < -ret_std_mult)
        & (~blackout)
    ).fillna(False)

    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    raw_vals = raw_signal.values

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_high = np.nan
    prev_close_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if i >= 1 and raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_high = high[i]
                prev_close_at_entry = close[i - 1]
        else:
            bars_held = i - entry_idx
            entry_range = entry_high - entry_low
            stop_level = entry_low - stop_mult * entry_range
            hit_stop = low[i] <= stop_level
            recovered = close[i] >= prev_close_at_entry
            timed_out = bars_held >= hold_bars

            if hit_stop or recovered or timed_out:
                exits.iat[i] = True
                in_position = False

    return entries, exits