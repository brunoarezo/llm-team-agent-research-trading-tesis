import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_larga": (60, 300, "int"),      # ventana de la media larga que define la estructura de carry
    "pend_barras": (5, 40, "int"),      # barras atrás para verificar que la media larga sigue ascendente
    "retro_win": (10, 80, "int"),       # ventana del máximo reciente que define el canal de retroceso
    "retro_k": (0.3, 2.0, "float"),     # múltiplo de ATR que acota el retroceso somero (banda superior)
    "hold_max": (10, 120, "int"),       # barras máximas en posición antes de salir por tiempo
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14).mean()


def indicators(df, sma_larga, pend_barras, retro_win, retro_k, hold_max):
    close = df["close"]
    high = df["high"]

    atr14 = _atr14(df)

    sma_long = close.rolling(sma_larga).mean()
    sma_long_prev = sma_long.shift(pend_barras)

    roll_max_high = high.rolling(retro_win).max()
    roll_max_high_prev1 = roll_max_high.shift(1)

    retro_upper = roll_max_high - retro_k * atr14
    retro_lower = roll_max_high - 2.5 * retro_k * atr14

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["sma_long"] = sma_long
    out["sma_long_prev"] = sma_long_prev
    out["roll_max_high"] = roll_max_high
    out["roll_max_high_prev1"] = roll_max_high_prev1
    out["retro_upper"] = retro_upper
    out["retro_lower"] = retro_lower
    return out


def generate_signals(df, sma_larga, pend_barras, retro_win, retro_k, hold_max):
    close = df["close"]
    ind = indicators(df, sma_larga, pend_barras, retro_win, retro_k, hold_max)

    # Tendencia intacta: media larga ascendente y precio por encima de ella
    trend_up = ind["sma_long"] > ind["sma_long_prev"]
    above_sma = close > ind["sma_long"]

    # Retroceso somero: dentro de la banda acotada bajo el máximo reciente
    shallow_retrace = (close < ind["retro_upper"]) & (close > ind["retro_lower"])

    # Confirmación de reanudación
    resumption = close > close.shift(1)

    raw_entry = trend_up & above_sma & shallow_retrace & resumption
    raw_entry = raw_entry.fillna(False)

    # Contador de barras desde la última señal de entrada (para salida por tiempo),
    # calculado de forma causal: cada disparo de entrada reinicia el contador.
    entry_id = raw_entry.cumsum()
    bars_since_entry = raw_entry.groupby(entry_id).cumcount()
    time_exit = (entry_id > 0) & (bars_since_entry >= hold_max)

    # Nuevo máximo del canal (retroceso completado) o ruptura de la estructura de carry
    new_high_break = close > ind["roll_max_high_prev1"]
    structure_broken = close < ind["sma_long"]

    raw_exit = (new_high_break | structure_broken | time_exit).fillna(False)

    entries = raw_entry.astype(bool)
    exits = raw_exit.astype(bool)

    return entries, exits