import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (60, 200, "int"),
    "n_retro": (5, 20, "int"),
    "k": (0.1, 0.6, "float"),
    "max_prof": (0.8, 2.5, "float"),
    "hold_max": (8, 30, "int"),
}


def indicators(df, n_largo, n_retro, k, max_prof, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo).mean()
    n_corto = max(5, n_largo // 6)
    sma_corto = close.rolling(n_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # Todo calculado con barras cerradas hasta t-1
    sma_largo_closed = sma_largo.shift(1)
    sma_corto_closed = sma_corto.shift(1)
    atr_closed = atr.shift(1)

    low_closed = low.shift(1)
    min_low_retro = low_closed.rolling(n_retro).min()

    banda_baja = min_low_retro + k * atr_closed
    profundidad = (sma_largo_closed - close.shift(1)) / atr_closed
    estructura_rota_nivel = sma_largo_closed - max_prof * atr_closed

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo_closed
    out["sma_corto"] = sma_corto_closed
    out["atr"] = atr_closed
    out["min_low_retro"] = min_low_retro
    out["banda_baja"] = banda_baja
    out["profundidad"] = profundidad
    out["estructura_rota_nivel"] = estructura_rota_nivel
    return out


def generate_signals(df, n_largo, n_retro, k, max_prof, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_retro, k, max_prof, hold_max)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    banda_baja = ind["banda_baja"]
    profundidad = ind["profundidad"]
    estructura_rota_nivel = ind["estructura_rota_nivel"]

    prev_close = close.shift(1)

    cond_estructura = prev_close > sma_largo
    cond_banda_baja = prev_close <= banda_baja
    cond_retroceso_contenido = profundidad < max_prof

    entry_signal = cond_estructura & cond_banda_baja & cond_retroceso_contenido
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_signal.values
    close_arr = close.values
    sma_corto_arr = sma_corto.values
    estructura_rota_arr = estructura_rota_nivel.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            resuelto = (
                not np.isnan(sma_corto_arr[i]) and close_arr[i] > sma_corto_arr[i]
            )
            tiempo_agotado = bars_in_trade >= hold_max
            estructura_rota = (
                not np.isnan(estructura_rota_arr[i])
                and close_arr[i] < estructura_rota_arr[i]
            )

            if resuelto or tiempo_agotado or estructura_rota:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits