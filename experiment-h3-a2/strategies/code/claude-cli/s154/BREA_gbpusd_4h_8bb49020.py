import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (8, 40, "int"),      # barras para el máximo de ruptura (idea central: 20)
    "exit_n": (5, 30, "int"),          # barras para el mínimo de salida (idea central: ~15)
    "atr_slow_n": (10, 40, "int"),     # ventana lenta del ATR de referencia (idea central: ~20)
    "atr_mult": (0.8, 1.8, "float"),   # cuánto debe superar el ATR rápido al lento para confirmar expansión
    "hold_max": (10, 100, "int"),      # barras máximas en posición antes de salir por tiempo
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, breakout_n, exit_n, atr_slow_n, atr_mult, hold_max):
    # atr_fast_n se deriva de atr_slow_n (aprox. un cuarto de la ventana lenta),
    # así atr_slow_n sigue siendo el único parámetro libre que controla ambas
    # ventanas de ATR.
    atr_fast_n = max(2, atr_slow_n // 4)

    tr = _true_range(df)
    atr_fast = tr.rolling(atr_fast_n, min_periods=atr_fast_n).mean()
    atr_slow = tr.rolling(atr_slow_n, min_periods=atr_slow_n).mean()

    # Máximo/mínimo de las N barras PREVIAS (excluye la barra actual con shift(1),
    # de modo que close pueda efectivamente superar ese nivel).
    rolling_high_prev = df["high"].shift(1).rolling(breakout_n, min_periods=breakout_n).max()
    rolling_low_prev = df["low"].shift(1).rolling(exit_n, min_periods=exit_n).min()

    atr_ratio = atr_fast / atr_slow

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_fast": atr_fast,
            "atr_slow": atr_slow,
            "atr_ratio": atr_ratio,
            "rolling_high_prev": rolling_high_prev,
            "rolling_low_prev": rolling_low_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, breakout_n, exit_n, atr_slow_n, atr_mult, hold_max):
    ind = indicators(df, breakout_n, exit_n, atr_slow_n, atr_mult, hold_max)

    # Condición de ruptura con expansión de rango confirmada en la barra ya cerrada.
    raw_entry = (df["close"] > ind["rolling_high_prev"]) & (
        ind["atr_fast"] > atr_mult * ind["atr_slow"]
    )
    raw_entry = raw_entry.fillna(False).to_numpy()

    # Condición de salida por ruptura del mínimo reciente.
    raw_exit_range = (df["close"] < ind["rolling_low_prev"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                in_position = True
                bars_in_position = 0
                entries[i] = True
        else:
            bars_in_position += 1
            if raw_exit_range[i] or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s