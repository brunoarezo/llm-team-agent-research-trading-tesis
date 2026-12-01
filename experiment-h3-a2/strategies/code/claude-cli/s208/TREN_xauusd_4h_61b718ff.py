import numpy as np
import pandas as pd

PARAM_SPACE = {
    "don_n": (30, 200, "int"),      # longitud del canal de Donchian de entrada (ruptura)
    "vol_mult": (1.0, 3.0, "float"),  # múltiplo de volumen de tics exigido en la ruptura
    "vol_n": (10, 60, "int"),       # ventana para la media de volumen de tics
    "exit_n": (10, 80, "int"),      # longitud del canal de Donchian de salida (más corto)
    "stop_atr": (1.0, 6.0, "float"),  # múltiplo de ATR para el trailing stop desde el máximo de la operación
}


def indicators(df, don_n, vol_mult, vol_n, exit_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian de entrada: máximo de las don_n barras CERRADAS anteriores
    donchian_high = high.shift(1).rolling(don_n, min_periods=don_n).max()

    # Canal de Donchian de salida: mínimo de las exit_n barras CERRADAS anteriores
    donchian_low_exit = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    # Media de volumen de tics de las últimas vol_n barras CERRADAS anteriores
    vol_ma = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()

    # ATR de 14 barras (usa solo información hasta la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "vol_ma": vol_ma,
            "atr14": atr14,
            "volume": volume,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_n, vol_mult, vol_n, exit_n, stop_atr):
    ind = indicators(df, don_n, vol_mult, vol_n, exit_n, stop_atr)

    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    donchian_high = ind["donchian_high"]
    donchian_low_exit = ind["donchian_low_exit"]
    vol_ma = ind["vol_ma"]
    atr14 = ind["atr14"]

    # Señal cruda de ruptura con filtro de participación (volumen de tics)
    raw_entry = (close > donchian_high) & (volume > vol_mult * vol_ma)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    atr_vals = atr14.values
    exit_low_vals = donchian_low_exit.values
    entry_vals = raw_entry.values

    in_position = False
    running_max_high = -np.inf

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                running_max_high = high_vals[i]
        else:
            if high_vals[i] > running_max_high:
                running_max_high = high_vals[i]

            atr_i = atr_vals[i]
            exit_low_i = exit_low_vals[i]

            exit_channel = (not np.isnan(exit_low_i)) and (close_vals[i] < exit_low_i)
            exit_trailing = (not np.isnan(atr_i)) and (
                close_vals[i] < running_max_high - stop_atr * atr_i
            )

            if exit_channel or exit_trailing:
                exits.iloc[i] = True
                in_position = False
                running_max_high = -np.inf

    return entries, exits