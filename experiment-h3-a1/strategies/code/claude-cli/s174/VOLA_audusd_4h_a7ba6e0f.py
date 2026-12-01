import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "pendiente_n": (5, 30, "int"),
    "pend_max": (0.0005, 0.02, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k_sigma, pendiente_n, pend_max, hold_max):
    # pend_max y hold_max no intervienen en el cálculo de estos indicadores
    # continuos (se usan como umbrales/temporizador en generate_signals),
    # pero se declaran para respetar la firma común del contrato.
    close = df["close"]

    # Media móvil de referencia y desviación típica de los retornos de la
    # misma ventana (proxy de volatilidad reciente).
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ret = close.pct_change()
    std_ret = ret.rolling(window=ma_n, min_periods=ma_n).std()

    # Banda inferior: media menos k_sigma desviaciones típicas de retorno,
    # expresada en unidades de precio.
    lower_band = ma * (1.0 - k_sigma * std_ret)

    # Pendiente relativa de la media, medida sobre pendiente_n barras hacia
    # atrás (sin usar información futura), para detectar tendencia bajista
    # establecida vs. mercado lateral.
    ma_lagged = ma.shift(pendiente_n)
    slope_pct = (ma - ma_lagged) / (ma_lagged * pendiente_n)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std_ret"] = std_ret
    out["lower_band"] = lower_band
    out["slope_pct"] = slope_pct
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, ma_n, k_sigma, pendiente_n, pend_max, hold_max):
    ind = indicators(df, ma_n, k_sigma, pendiente_n, pend_max, hold_max)
    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    slope_pct = ind["slope_pct"]

    # Condición de entrada cruda: cierre por debajo de la banda de
    # desviación y pendiente de la media plana en valor absoluto (sin
    # tendencia bajista establecida). Comparaciones con NaN dan False,
    # así que las barras iniciales sin ventana completa quedan excluidas.
    raw_entry = (close < lower_band) & (slope_pct.abs() < pend_max)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            price_recovered = close_vals[i] > ma_vals[i]
            time_out = bars_held >= hold_max
            if price_recovered or time_out:
                exits.iat[i] = True
                in_position = False

    return entries, exits