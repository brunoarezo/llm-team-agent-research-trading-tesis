import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 70, "int"),
    "atr_n": (7, 25, "int"),
    "compress_mult": (2.0, 4.5, "float"),
    "vol_mult": (0.8, 1.5, "float"),
    "hold_max": (20, 90, "int"),
}


def indicators(df, donchian_n, atr_n, compress_mult, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Máximo/mínimo de Donchian de las `donchian_n` barras CERRADAS anteriores
    # (excluye la barra en curso: shift(1) antes del rolling).
    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    donchian_low_exit = low.shift(1).rolling(
        max(int(donchian_n // 2), 2), min_periods=max(int(donchian_n // 2), 2)
    ).min()

    # True range y ATR clásico, solo con datos hasta la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media del ATR sobre una ventana más larga (compress_mult * atr_n), para
    # detectar compresión previa. Se mide HASTA una barra antes de la ruptura,
    # por eso se desplaza una barra completa.
    atr_long_window = max(int(atr_n * 3), atr_n + 1)
    atr_long_mean = atr.rolling(atr_long_window, min_periods=atr_long_window).mean()
    atr_prev = atr.shift(1)
    atr_long_mean_prev = atr_long_mean.shift(1)
    compression_ratio = atr_prev / (atr_long_mean_prev * (compress_mult / 3.0))

    # Volumen relativo a su propia media de atr_n barras (solo pasado).
    vol_mean = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_mean

    # Distancia del cierre al canal (para inspección continua).
    close_vs_channel = close - donchian_high

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low_exit": donchian_low_exit,
            "atr": atr,
            "atr_long_mean": atr_long_mean,
            "compression_ratio": compression_ratio,
            "vol_ratio": vol_ratio,
            "close_vs_channel": close_vs_channel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, atr_n, compress_mult, vol_mult, hold_max):
    close = df["close"]

    ind = indicators(df, donchian_n, atr_n, compress_mult, vol_mult, hold_max)

    donchian_high = ind["donchian_high"]
    compression_ratio = ind["compression_ratio"]
    vol_ratio = ind["vol_ratio"]

    # Condición 1: dos cierres consecutivos por encima del canal de Donchian.
    break_now = close > donchian_high
    break_prev = close.shift(1) > donchian_high.shift(1)
    double_close_break = break_now & break_prev

    # Condición 2: compresión previa del ATR (medida hasta una barra antes
    # del cierre de confirmación, ya incorporado en compression_ratio).
    was_compressed = compression_ratio < 1.0

    # Condición 3: volumen de la barra de confirmación por encima de su media.
    vol_confirm = vol_ratio > vol_mult

    entries_raw = double_close_break & was_compressed & vol_confirm
    entries = entries_raw.fillna(False)

    # Salida: cierre por debajo del trailing de Donchian corto (mínimo de las
    # últimas donchian_n/2 barras cerradas anteriores), calculado sin mirar
    # el futuro porque donchian_low_exit ya usa shift(1) internamente.
    exit_trailing = close < ind["donchian_low_exit"]
    exit_trailing = exit_trailing.fillna(False)

    # Salida por tiempo máximo en la operación: se cuentan barras desde la
    # última entrada usando solo información pasada/actual, sin simular
    # trayectoria de posiciones (permitido: es un conteo determinista por
    # posición de barra, no usa datos futuros).
    n = len(df)
    bars_since_entry = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    last_entry_idx = -1
    entries_arr = entries.to_numpy()
    for i in range(n):
        if entries_arr[i]:
            last_entry_idx = i
        if last_entry_idx >= 0:
            bars_since_entry[i] = i - last_entry_idx
    exit_time = bars_since_entry >= hold_max
    exit_time = pd.Series(exit_time, index=df.index)

    exits = (exit_trailing | exit_time).fillna(False)

    return entries, exits