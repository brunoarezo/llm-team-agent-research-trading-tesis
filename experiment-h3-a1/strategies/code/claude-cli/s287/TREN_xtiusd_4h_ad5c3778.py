import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (40, 80, "int"),
    "exit_n": (10, 30, "int"),
    "ma_fast": (10, 40, "int"),
    "ma_slow": (40, 100, "int"),
}


def indicators(df, don_n, exit_n, ma_fast, ma_slow):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de Donchian de entrada: máximo de don_n barras ANTERIORES a la
    # barra de señal (no incluye la propia barra de señal en su cálculo).
    donchian_high_entry = high.shift(1).rolling(don_n, min_periods=don_n).max()

    # Canal de salida (trailing, más corto): mínimo de exit_n barras
    # anteriores a la barra de señal, tampoco incluye la propia barra.
    donchian_low_exit = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    # Medias móviles para el filtro de tendencia / cruce de salida.
    sma_fast = close.rolling(ma_fast, min_periods=ma_fast).mean()
    sma_slow = close.rolling(ma_slow, min_periods=ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["trend_spread"] = sma_fast - sma_slow
    out["breakout_spread"] = close - donchian_high_entry
    out["exit_spread"] = close - donchian_low_exit
    return out


def generate_signals(df, don_n, exit_n, ma_fast, ma_slow):
    close = df["close"]

    ind = indicators(df, don_n, exit_n, ma_fast, ma_slow)

    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]

    # Condición evaluada sobre la barra CERRADA (índice i): ruptura de canal
    # (el canal no incluye la propia barra, por el shift(1) en indicators)
    # Y filtro de tendencia (media rápida por encima de la lenta).
    breakout_cond = close > donchian_high_entry
    trend_cond = sma_fast > sma_slow
    entry_signal_bar = breakout_cond & trend_cond

    # La entrada se ejecuta en la apertura de la barra SIGUIENTE a la señal.
    entries = entry_signal_bar.shift(1).fillna(False).astype(bool)

    # Salida: cierre por debajo del canal corto de salida, o la media rápida
    # cruza por debajo de la lenta. Igual que en la entrada, la condición se
    # evalúa sobre la barra cerrada y se ejecuta en la apertura siguiente.
    channel_exit_cond = close < donchian_low_exit
    ma_cross_down_cond = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))
    exit_signal_bar = channel_exit_cond | ma_cross_down_cond

    exits = exit_signal_bar.shift(1).fillna(False).astype(bool)

    return entries, exits