import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (80, 250, "int"),
    "n_rapido": (10, 40, "int"),
    "slope_lookback_div": (2, 6, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_lento, n_rapido, slope_lookback_div, hold_max):
    close = df["close"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()
    sma_rapida = close.rolling(n_rapido).mean()

    slope_lb = max(int(n_lento // slope_lookback_div), 1)
    sma_lenta_prev = sma_lenta.shift(slope_lb)
    sma_lenta_creciente = sma_lenta - sma_lenta_prev

    tendencia_alcista = (close > sma_lenta) & (sma_lenta_creciente > 0)

    max_prev_rapido = close.rolling(n_rapido).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["sma_lenta_slope"] = sma_lenta_creciente
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["low_bajo_rapida"] = (low < sma_rapida).astype(float)
    out["close_sobre_rapida"] = (close > sma_rapida).astype(float)
    out["max_prev_rapido"] = max_prev_rapido
    return out


def generate_signals(df, n_lento, n_rapido, slope_lookback_div, hold_max):
    close = df["close"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()
    sma_rapida = close.rolling(n_rapido).mean()

    slope_lb = max(int(n_lento // slope_lookback_div), 1)
    sma_lenta_prev = sma_lenta.shift(slope_lb)
    tendencia_alcista = (close > sma_lenta) & (sma_lenta > sma_lenta_prev)

    # Retroceso tipo A: mecha por debajo de la media rápida pero cierre por encima (rechazo intrabarra)
    retroceso_intrabar = (low < sma_rapida) & (close > sma_rapida)

    # Retroceso tipo B: cierre cruza por debajo de la media rápida tras 2 barras previas por encima
    sobre_rapida = close > sma_rapida
    sobre_rapida_prev1 = sobre_rapida.shift(1)
    sobre_rapida_prev2 = sobre_rapida.shift(2)
    cruce_bajista = (close < sma_rapida) & sobre_rapida_prev1.fillna(False) & sobre_rapida_prev2.fillna(False)

    retroceso = retroceso_intrabar | cruce_bajista

    entries = tendencia_alcista & retroceso
    entries = entries.fillna(False)

    max_prev_rapido = close.rolling(n_rapido).max().shift(1)
    continuacion_completada = close > max_prev_rapido
    tendencia_rota = close < sma_lenta

    exits_signal = (continuacion_completada | tendencia_rota).fillna(False)

    # Aplicar límite de barras en posición (hold_max) combinando con la salida por señal.
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if exits_signal_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits