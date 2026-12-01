import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 50, "int"),   # longitud del canal de Donchian de entrada
    "vol_n": (5, 40, "int"),         # ventana de la media de actividad de tics (volumen)
    "mult_vol": (1.0, 3.0, "float"), # múltiplo exigido de expansión de actividad sobre su media
    "exit_n": (5, 30, "int"),        # longitud del canal de Donchian de salida (más corto que el de entrada)
    "hold_max": (10, 80, "int"),     # parada temporal en barras si no se activa la salida por canal
}


def indicators(df, donchian_n, vol_n, mult_vol, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Nivel de ruptura: máximo de las donchian_n barras ANTERIORES a la actual
    # (shift(1) evita incluir la propia barra en curso, sin usar información futura).
    donchian_high_prev = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)

    # Media reciente de actividad de tics, también calculada solo con barras pasadas.
    vol_ma_prev = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)

    # Ratio de expansión de actividad de la barra actual frente a su propia media reciente.
    vol_ratio = volume / vol_ma_prev

    # Posición del cierre dentro del rango de la propia barra ya cerrada (0=low, 1=high).
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    # Canal de salida, más corto, también construido solo con barras pasadas.
    exit_low_prev = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["exit_low_prev"] = exit_low_prev
    return out


def generate_signals(df, donchian_n, vol_n, mult_vol, exit_n, hold_max):
    ind = indicators(df, donchian_n, vol_n, mult_vol, exit_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    # (a) ruptura de máximos previos, (b) expansión de actividad de tics,
    # (c) cierre en el tercio superior del rango de la barra de ruptura.
    cond_breakout = close > ind["donchian_high_prev"]
    cond_volume = volume > (mult_vol * ind["vol_ma_prev"])
    cond_upper_third = ind["close_pos"] >= (2.0 / 3.0)

    entries = (cond_breakout & cond_volume & cond_upper_third)
    entries = entries.fillna(False).astype(bool)

    # Salida por canal de Donchian corto (evaluado sobre barra cerrada).
    exits_channel = (close < ind["exit_low_prev"]).fillna(False)

    # Salida por parada temporal: cuenta barras desde la última entrada.
    n = len(df)
    positions = np.arange(n, dtype=float)
    entry_positions = np.where(entries.to_numpy(), positions, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill()

    has_open_ref = last_entry_pos.notna().to_numpy()
    bars_since_entry = positions - last_entry_pos.to_numpy()
    exits_time = has_open_ref & (bars_since_entry >= hold_max)

    exits = exits_channel.to_numpy() | exits_time
    exits = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits