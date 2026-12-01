import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 40, "int"),          # ventana de referencia para rango, ATR y desplazamiento neto
    "M": (5, 40, "int"),           # barras máximas en posición (limite temporal)
    "k": (1.0, 3.0, "float"),      # multiplicador de expansión de ATR frente a su media de 4N barras
    "eff_thresh": (0.2, 0.8, "float"),  # umbral de ratio de eficiencia (desplazamiento neto / suma de TR)
    "stop_mult": (0.2, 1.2, "float"),   # múltiplo de ATR para el stop por ruptura real de rango
}


def indicators(df, N, M, k, eff_thresh, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range clásico, sin usar información futura
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=N, min_periods=N).mean()
    atr_avg = atr.rolling(window=4 * N, min_periods=4 * N).mean()
    atr_ratio = atr / atr_avg

    # Desplazamiento neto vs. suma de rangos verdaderos -> ratio de eficiencia
    net_displacement = (close - close.shift(N)).abs()
    sum_tr = tr.rolling(window=N, min_periods=N).sum()
    efficiency_ratio = net_displacement / sum_tr

    # Rango de las últimas N barras (incluye la barra actual, ya cerrada)
    roll_max = high.rolling(window=N, min_periods=N).max()
    roll_min = low.rolling(window=N, min_periods=N).min()
    range_width = roll_max - roll_min
    range_median = (roll_max + roll_min) / 2.0
    lower_third_level = roll_min + range_width / 3.0

    stop_level = roll_min - stop_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["atr_ratio"] = atr_ratio
    out["net_displacement"] = net_displacement
    out["sum_tr"] = sum_tr
    out["efficiency_ratio"] = efficiency_ratio
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["range_median"] = range_median
    out["lower_third_level"] = lower_third_level
    out["stop_level"] = stop_level
    return out


def generate_signals(df, N, M, k, eff_thresh, stop_mult):
    ind = indicators(df, N, M, k, eff_thresh, stop_mult)
    close = df["close"]

    # (1) expansión de volatilidad: ATR actual muy por encima de su media de 4N barras
    expansion = ind["atr_ratio"] > k

    # (2) movimiento sin dirección: el desplazamiento neto es pequeño frente al recorrido total
    no_direction = ind["efficiency_ratio"] < eff_thresh

    # (3) lado barato del rango: cierre en el tercio inferior de las últimas N barras
    cheap_side = close <= ind["lower_third_level"]

    entries = (expansion & no_direction & cheap_side).fillna(False)

    # Salida por reversión a la mediana del rango
    price_exit = (close >= ind["range_median"]).fillna(False)

    # Salida por stop: ruptura real por debajo del mínimo del rango menos un múltiplo de ATR
    stop_exit = (close < ind["stop_level"]).fillna(False)

    # Salida por límite temporal: M barras después de cada entrada
    time_exit = entries.shift(M).fillna(False).astype(bool)

    exits = (price_exit | stop_exit | time_exit).fillna(False)

    return entries, exits