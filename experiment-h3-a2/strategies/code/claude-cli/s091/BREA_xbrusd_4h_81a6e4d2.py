import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (10, 60, "int"),        # longitud del canal de Donchian de entrada
    "trend_n": (50, 300, "int"),     # media móvil lenta que define la tendencia larga
    "exit_n": (5, 40, "int"),        # longitud del canal de Donchian de salida
    "hold_max": (10, 100, "int"),    # máximo de barras en posición
}


def indicators(df, don_n, trend_n, exit_n, hold_max):
    close = df["close"]

    # Máximo de las don_n barras cerradas ANTERIORES (excluye la barra actual)
    donchian_high = close.shift(1).rolling(window=don_n, min_periods=don_n).max()

    # Mínimo de las exit_n barras cerradas ANTERIORES (excluye la barra actual)
    donchian_low = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    # Media móvil lenta de tendencia (usa solo cierres hasta la barra actual)
    trend_sma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["trend_sma"] = trend_sma
    out["dist_to_breakout"] = close - donchian_high
    out["dist_to_trend"] = close - trend_sma
    return out


def generate_signals(df, don_n, trend_n, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, don_n, trend_n, exit_n, hold_max)

    donchian_high = ind["donchian_high"]
    donchian_low = ind["donchian_low"]
    trend_sma = ind["trend_sma"]

    # --- Entrada: ruptura del canal de Donchian a favor de la tendencia larga ---
    entries = (close > donchian_high) & (close > trend_sma)
    entries = entries.fillna(False)

    # --- Salidas basadas en indicadores continuos (sin mirar al futuro) ---
    exit_breakdown = (close < donchian_low).fillna(False)
    exit_trend = (close < trend_sma).fillna(False)

    # --- Salida por tiempo máximo en posición ---
    # Se calcula, para cada barra, cuántas barras han pasado desde la última
    # señal de entrada (usando solo información pasada vía índice + ffill).
    n = len(df)
    bar_pos = np.arange(n)
    entry_bar_idx = np.where(entries.to_numpy(), bar_pos, np.nan)
    last_entry_bar = pd.Series(entry_bar_idx, index=df.index).ffill()
    bars_since_entry = pd.Series(bar_pos, index=df.index) - last_entry_bar
    exit_hold = (bars_since_entry >= hold_max) & last_entry_bar.notna()
    exit_hold = exit_hold.fillna(False)

    exits = exit_breakdown | exit_trend | exit_hold

    return entries, exits