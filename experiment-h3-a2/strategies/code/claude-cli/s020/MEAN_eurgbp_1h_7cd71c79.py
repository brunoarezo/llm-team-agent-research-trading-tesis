import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "k_ent": (0.3, 3.0, "float"),
    "n_salida": (5, 30, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, n_rango, k_ent, n_salida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Rango medio de las n_rango barras cerradas anteriores (excluye la actual)
    avg_range = tr.rolling(n_rango).mean().shift(1)

    # Suelo reciente: mínimo de las n_rango barras anteriores, excluida la actual
    floor_prev = low.rolling(n_rango).min().shift(1)

    # Umbral de entrada: suelo menos k_ent veces el rango medio
    entry_threshold = floor_prev - k_ent * avg_range

    # Media móvil simple de n_salida barras para la salida (sobre cierres cerrados,
    # incluye la barra actual ya cerrada al momento de evaluar la señal)
    sma_salida = close.rolling(n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["avg_range"] = avg_range
    out["floor_prev"] = floor_prev
    out["entry_threshold"] = entry_threshold
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_rango, k_ent, n_salida, hold_bars):
    ind = indicators(df, n_rango, k_ent, n_salida, hold_bars)
    close = df["close"]

    valid = ind["avg_range"].notna() & ind["floor_prev"].notna()
    entries = valid & (close < ind["entry_threshold"])

    sma_salida = ind["sma_salida"]
    cross_up_exit = sma_salida.notna() & (close > sma_salida)

    entries = entries.fillna(False)
    cross_up_exit = cross_up_exit.fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entries_arr = entries.to_numpy()
    cross_arr = cross_up_exit.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if cross_arr[i] or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits