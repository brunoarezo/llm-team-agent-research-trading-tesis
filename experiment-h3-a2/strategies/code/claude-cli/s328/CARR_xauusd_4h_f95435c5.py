import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 260, "int"),
    "ma_corto": (10, 40, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_largo, ma_corto, k_banda, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_corto = close.rolling(ma_corto).mean()

    slope_lag = max(int(ma_largo // 2), 1)
    sma_largo_prev = sma_largo.shift(slope_lag)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    banda_inferior = sma_corto - k_banda * atr

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_largo_prev"] = sma_largo_prev
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    return out


def generate_signals(df, ma_largo, ma_corto, k_banda, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_largo, ma_corto, k_banda, atr_n, hold_max)

    estructura_alcista = (close > ind["sma_largo"]) & (
        ind["sma_largo"] > ind["sma_largo_prev"]
    )
    retroceso = close < ind["banda_inferior"]

    condicion_entrada = estructura_alcista & retroceso
    condicion_entrada = condicion_entrada.fillna(False)

    # La condición se evalúa con el cierre de la barra anterior;
    # la entrada se ejecuta en la apertura de la barra siguiente.
    entries = condicion_entrada.shift(1).fillna(False).astype(bool)

    recuperacion = (close > ind["sma_corto"]).fillna(False)
    recuperacion_senal = recuperacion.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries_arr = entries.to_numpy()
    recuperacion_arr = recuperacion_senal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if recuperacion_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits