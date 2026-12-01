import numpy as np
import pandas as pd

# Estrategia: "Purga de apalancamiento con recuperación intrabarra" (venta de prima de
# volatilidad en XAUUSD 4H).
#
# Tesis: en oro, una expansión bajista muy superior al rango habitual (ATR) suele ser
# liquidación forzada de posiciones apalancadas (margin calls), no venta discrecional.
# Esa oferta es inelástica al precio y se agota rápido. Se identifica la barra donde
# terminó la purga exigiendo dos condiciones sobre la MISMA barra ya cerrada:
#   1) Su rango (high-low) es una expansión genuina: > range_mult * ATR(look_n) previo.
#   2) Marcó el mínimo de las últimas look_n barras (el extremo de la purga).
#   3) A pesar de ese mínimo extremo, cerró en la parte alta de su propio rango
#      (close_position > close_pos): la oferta forzada se agotó antes del cierre.
# Se compra al CIERRE de esa barra (no en la mecha). Se sale cuando el precio recupera
# la media móvil (ma_n) -señal de que la presión vendedora forzada ya no domina- o tras
# hold_max barras sin haberla alcanzado, lo que ocurra primero.

PARAM_SPACE = {
    "look_n": (5, 40, "int"),        # ventana compartida para ATR y mínimo de N barras
    "range_mult": (1.0, 3.0, "float"),  # múltiplo de ATR que define "expansión genuina"
    "close_pos": (0.5, 0.9, "float"),   # posición mínima del cierre dentro del rango
    "ma_n": (10, 60, "int"),         # media móvil de salida
    "hold_max": (3, 30, "int"),      # barras máximas en posición
}


def indicators(df, look_n, range_mult, close_pos, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras PREVIAS a la actual (shift(1) tras el rolling mean),
    # para que la barra de expansión se compare contra la volatilidad anterior a ella.
    atr = true_range.rolling(look_n).mean().shift(1)

    bar_range = high - low
    # Mínimo de las últimas look_n barras CERRADAS, incluyendo la barra actual
    # (ya cerrada en el momento de evaluar la señal): no hay look-ahead.
    rolling_low = low.rolling(look_n).min()

    safe_range = bar_range.replace(0, np.nan)
    close_position = (close - low) / safe_range

    # Media móvil causal (solo datos pasados y presentes) usada como gatillo de salida.
    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "rolling_low": rolling_low,
            "close_position": close_position,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, look_n, range_mult, close_pos, ma_n, hold_max):
    ind = indicators(df, look_n, range_mult, close_pos, ma_n, hold_max)

    entry_condition = (
        (ind["bar_range"] > range_mult * ind["atr"])
        & (df["low"] <= ind["rolling_low"])
        & (ind["close_position"] > close_pos)
    ).fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    ma_vals = ind["ma"].to_numpy()
    entry_vals = entry_condition.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            exit_signal = False

            ma_i = ma_vals[i]
            if not np.isnan(ma_i) and close_vals[i] > ma_i:
                exit_signal = True
            if bars_since_entry >= hold_max:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits