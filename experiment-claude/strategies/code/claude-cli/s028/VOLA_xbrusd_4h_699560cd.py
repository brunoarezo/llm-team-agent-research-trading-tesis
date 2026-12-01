import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "n_exp": (2, 6, "int"),
    "q_norm": (0.5, 1.2, "float"),
    "hold_bars": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_periodo, n_exp, q_norm, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_periodo).mean()

    # Valores desplazados una barra: todo se evalúa con información ya
    # cerrada al momento de decidir la entrada/salida en la barra actual.
    tr_prev = tr.shift(1)
    atr_prev = atr.shift(1)
    tr_prev2 = tr.shift(2)

    expandido = tr_prev > atr_prev
    # Cuenta cuántas de las últimas n_exp barras cerradas (previas a la
    # actual) estuvieron en régimen expandido.
    n_expandidas = expandido.rolling(n_exp).sum()

    agotamiento = tr_prev < tr_prev2
    midpoint_prev = (df["high"].shift(1) + df["low"].shift(1)) / 2.0
    cierre_fuerte = df["close"].shift(1) > midpoint_prev

    normalizado = tr_prev < (q_norm * atr_prev)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["tr_prev"] = tr_prev
    out["atr_prev"] = atr_prev
    out["n_expandidas"] = n_expandidas
    out["agotamiento"] = agotamiento.astype(float)
    out["cierre_fuerte"] = cierre_fuerte.astype(float)
    out["normalizado"] = normalizado.astype(float)
    return out


def generate_signals(df, atr_periodo, n_exp, q_norm, hold_bars):
    ind = indicators(df, atr_periodo, n_exp, q_norm, hold_bars)

    regimen_expandido = ind["n_expandidas"] >= n_exp
    agotamiento = ind["agotamiento"] > 0
    cierre_fuerte = ind["cierre_fuerte"] > 0

    entries = (regimen_expandido & agotamiento & cierre_fuerte).fillna(False)

    normalizado = (ind["normalizado"] > 0).fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = -1
    en_posicion = False

    entries_arr = entries.to_numpy()
    normalizado_arr = normalizado.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - entry_idx
            if normalizado_arr[i] or barras_transcurridas >= hold_bars:
                exits_arr[i] = True
                en_posicion = False
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits