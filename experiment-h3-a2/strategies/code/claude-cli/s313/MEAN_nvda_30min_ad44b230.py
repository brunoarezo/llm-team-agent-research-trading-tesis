import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, n_bars, atr_n, drop_atr, hold_bars):
    atr = _atr(df, atr_n)
    # Máximo de cierres de las últimas n_bars barras CERRADAS (excluye la barra actual)
    rolling_max_close = df["close"].shift(1).rolling(n_bars, min_periods=n_bars).max()
    d = (df["close"] - rolling_max_close) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["d"] = d
    return out


def generate_signals(df, n_bars, atr_n, drop_atr, hold_bars):
    ind = indicators(df, n_bars, atr_n, drop_atr, hold_bars)
    atr = ind["atr"]
    rolling_max_close = ind["rolling_max_close"]
    d = ind["d"]

    session_date = df.index.normalize()
    # Barra actual NO es la primera de su sesión (usa solo info conocida a la barra actual)
    is_not_first_bar = pd.Series(session_date, index=df.index).eq(
        pd.Series(session_date, index=df.index).shift(1)
    ).fillna(False)

    entries = (d < -drop_atr) & is_not_first_bar & d.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    dates_arr = session_date.values
    close_arr = df["close"].values
    max_close_arr = rolling_max_close.values
    atr_arr = atr.values

    for i in entry_idx:
        target_recover = max_close_arr[i] - 0.5 * atr_arr[i]
        exit_i = None
        # buscar hacia adelante hasta hold_bars barras o fin de sesión
        for j in range(i + 1, min(i + 1 + hold_bars, n)):
            # cierre forzoso si j es la última barra de la sesión de i
            is_last_of_session = (j == n - 1) or (dates_arr[j] != dates_arr[j + 1] if j + 1 < n else True)
            if dates_arr[j] != dates_arr[i]:
                # ya cruzó a otra sesión: cerrar en la barra anterior (última de la sesión de entrada)
                exit_i = j - 1
                break
            if not np.isnan(close_arr[j]) and close_arr[j] >= target_recover:
                exit_i = j
                break
            if j - i >= hold_bars:
                exit_i = j
                break
            if is_last_of_session:
                exit_i = j
                break
        if exit_i is None:
            # no se encontró salida dentro del rango explorado: forzar en el último índice visitado válido
            last_j = min(i + hold_bars, n - 1)
            # retroceder si eso cruza de sesión
            while last_j > i and dates_arr[last_j] != dates_arr[i]:
                last_j -= 1
            exit_i = last_j
        if exit_i > i:
            exits.iloc[exit_i] = True
        elif exit_i == i:
            # forzar cierre en la barra siguiente si no hay margen (evita señal simultánea)
            if i + 1 < n:
                exits.iloc[i + 1] = True

    return entries, exits