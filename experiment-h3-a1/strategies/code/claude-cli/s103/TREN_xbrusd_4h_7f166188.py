import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_n": (25, 80, "int"),      # longitud del canal de Donchian de entrada
    "exit_n": (5, 20, "int"),        # longitud del canal de Donchian de salida (asimétrico, < entry_n)
    "trend_n": (50, 250, "int"),     # media móvil simple de dirección de largo plazo
    "stop_atr": (2.0, 6.0, "float"), # múltiplo de ATR(14) para el stop de trailing
}


def indicators(df, entry_n, exit_n, trend_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las entry_n barras ANTERIORES (excluye la barra actual)
    donchian_high = high.shift(1).rolling(entry_n).max()

    # Canal de salida (opuesto y más corto): mínimo de las exit_n barras ANTERIORES
    donchian_low = low.shift(1).rolling(exit_n).min()

    # Filtro de tendencia de largo plazo
    trend_sma = close.rolling(trend_n).mean()

    # ATR de 14 barras (True Range clásico, usando solo la barra actual y el cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    out["trend_sma"] = trend_sma
    out["atr"] = atr
    # stop_atr no genera una serie propia: solo escala el ATR en generate_signals,
    # pero se expone aquí el nivel de referencia para inspección
    out["atr_stop_distance"] = atr * stop_atr
    return out


def generate_signals(df, entry_n, exit_n, trend_n, stop_atr):
    ind = indicators(df, entry_n, exit_n, trend_n, stop_atr)
    close = df["close"]

    entry_cond = (
        ind["donchian_high"].notna()
        & ind["trend_sma"].notna()
        & (close > ind["donchian_high"])
        & (close > ind["trend_sma"])
    ).to_numpy()

    exit_channel_cond = (
        ind["donchian_low"].notna() & (close < ind["donchian_low"])
    ).to_numpy()

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    trail_max = -np.inf

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                trail_max = close_vals[i]
        else:
            # Actualiza el máximo alcanzado en la operación con el cierre de la barra actual
            if close_vals[i] > trail_max:
                trail_max = close_vals[i]

            atr_i = atr_vals[i]
            if not np.isnan(atr_i):
                stop_level = trail_max - stop_atr * atr_i
                hit_stop = close_vals[i] < stop_level
            else:
                hit_stop = False

            hit_channel = exit_channel_cond[i]

            if hit_stop or hit_channel:
                exits_arr[i] = True
                in_position = False
                trail_max = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits