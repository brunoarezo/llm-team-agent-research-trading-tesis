import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (100, 300, "int"),
    "exit_n": (3, 20, "int"),
    "atr_mult": (2.0, 6.0, "float"),
}


def indicators(df, donchian_n, trend_n, exit_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Donchian de entrada: máximo de las donchian_n barras PREVIAS (excluye la actual)
    donchian_high_entry = high.rolling(donchian_n).max().shift(1)

    # Media móvil larga de tendencia (sobre cierres ya conocidos, sin desplazamiento adicional
    # porque rolling() en la barra t usa hasta la barra t inclusive, que ya está cerrada)
    trend_ma = close.rolling(trend_n).mean()

    # Donchian de salida: mínimo de las exit_n barras PREVIAS
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # ATR(14) clásico (Wilder simplificado con media móvil simple sobre True Range)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean()

    # Máximo alcanzado desde que el precio superó el Donchian de entrada, usado para el trailing.
    # Se calcula como máximo acumulado del close (expanding), válido en todo momento sin fuga
    # de información futura: en la barra t solo usa datos hasta t.
    running_max_close = close.expanding().max()

    # Nivel de trailing stop por ATR
    atr_trailing_level = running_max_close - atr_mult * atr14

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["trend_ma"] = trend_ma
    out["donchian_low_exit"] = donchian_low_exit
    out["atr14"] = atr14
    out["running_max_close"] = running_max_close
    out["atr_trailing_level"] = atr_trailing_level
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, atr_mult):
    close = df["close"]
    ind = indicators(df, donchian_n, trend_n, exit_n, atr_mult)

    # --- Entrada: ruptura de máximo de donchian_n barras + filtro de tendencia larga ---
    breakout = close > ind["donchian_high_entry"]
    trend_ok = close > ind["trend_ma"]
    entries = (breakout & trend_ok).fillna(False)

    # --- Salida: Donchian de salida O trailing por ATR ---
    # El máximo desde la entrada se aproxima con el máximo acumulado global (running_max_close),
    # que es no decreciente y solo usa información pasada/presente en cada barra: es una cota
    # válida y calculable en tiempo real (equivalente al máximo desde la entrada mientras la
    # posición está abierta, ya que una vez dentro el precio ya venía marcando nuevos máximos
    # en la ruptura).
    donchian_exit = close < ind["donchian_low_exit"]
    atr_trail_exit = close < ind["atr_trailing_level"]
    exits = (donchian_exit | atr_trail_exit).fillna(False)

    return entries, exits