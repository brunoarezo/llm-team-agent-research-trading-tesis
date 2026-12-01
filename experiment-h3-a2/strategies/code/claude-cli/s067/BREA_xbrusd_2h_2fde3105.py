import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_entry": (20, 100, "int"),       # ventana Donchian de ruptura (N barras previas, N≈55)
    "m_exit": (10, 50, "int"),         # ventana Donchian de salida opuesta (M barras previas, M≈20)
    "close_frac": (0.4, 0.9, "float"), # fracción mínima del rango de la barra que debe ocupar el cierre (tercio superior ≈0.66)
    "range_mult": (1.2, 4.0, "float"), # rango máximo de la barra de entrada, en múltiplos de ATR(20), para evitar velas de agotamiento
    "k_stop": (1.5, 5.0, "float"),     # stop de volatilidad: distancia en múltiplos de ATR(20) desde el máximo alcanzado en la operación
}

_ATR_PERIOD = 20     # ventana fija para el ATR (no es parámetro libre: solo escala el filtro/stop, no aporta un grado de libertad adicional)
_MAX_BARS = 120      # tiempo máximo en posición (barras), fijado por el diseño de la idea


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_entry, m_exit, close_frac, range_mult, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo/mínimo de Donchian calculados SOLO con barras previas (excluye la barra en curso).
    donchian_upper = high.shift(1).rolling(n_entry, min_periods=n_entry).max()
    donchian_lower_exit = low.shift(1).rolling(m_exit, min_periods=m_exit).min()

    tr = _true_range(df)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    bar_range = (high - low)
    # Posición del cierre dentro del rango propio de la barra (0 = mínimo, 1 = máximo).
    close_position = (close - low) / bar_range.replace(0, np.nan)

    range_atr_ratio = bar_range / atr

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
            "atr": atr,
            "close_position": close_position,
            "range_atr_ratio": range_atr_ratio,
            "bar_range": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entry, m_exit, close_frac, range_mult, k_stop):
    ind = indicators(df, n_entry, m_exit, close_frac, range_mult, k_stop)

    close = df["close"]
    high = df["high"]

    breakout_signal = (
        (close > ind["donchian_upper"])
        & (ind["close_position"] > close_frac)
        & (ind["range_atr_ratio"] <= range_mult)
    ).fillna(False).to_numpy()

    donchian_exit_level = ind["donchian_lower_exit"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = -np.inf
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if breakout_signal[i]:
                entries[i] = True
                in_position = True
                highest_since_entry = high_arr[i]
                bars_in_trade = 0
            continue

        # Ya estamos en posición: actualizar estado de la operación con la barra actual (cerrada).
        bars_in_trade += 1
        if high_arr[i] > highest_since_entry:
            highest_since_entry = high_arr[i]

        atr_i = atr_arr[i]
        donchian_exit_i = donchian_exit_level[i]
        close_i = close_arr[i]

        cond_donchian_exit = (not np.isnan(donchian_exit_i)) and (close_i < donchian_exit_i)

        if not np.isnan(atr_i):
            stop_level = highest_since_entry - k_stop * atr_i
            cond_vol_stop = close_i < stop_level
        else:
            cond_vol_stop = False

        cond_time_stop = bars_in_trade >= _MAX_BARS

        if cond_donchian_exit or cond_vol_stop or cond_time_stop:
            exits[i] = True
            in_position = False
            highest_since_entry = -np.inf
            bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits