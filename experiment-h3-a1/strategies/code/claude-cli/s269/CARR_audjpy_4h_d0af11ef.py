import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (50, 300, "int"),
    "n_corta": (5, 30, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_tendencia, n_corta, k_banda, hold_max):
    close = df["close"]

    ma_larga = close.rolling(n_tendencia).mean()
    ma_corta = close.rolling(n_corta).mean()
    std_corta = close.rolling(n_corta).std()

    ma_larga_prev = ma_larga.shift(n_corta)
    tendencia_alcista = (close > ma_larga) & (ma_larga > ma_larga_prev)

    banda_inferior = ma_corta - k_banda * std_corta
    retroceso = close < banda_inferior

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["ma_corta"] = ma_corta
    out["std_corta"] = std_corta
    out["ma_larga_prev"] = ma_larga_prev
    out["banda_inferior"] = banda_inferior
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso"] = retroceso.astype(float)

    return out


def generate_signals(df, n_tendencia, n_corta, k_banda, hold_max):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_corta, k_banda, hold_max)

    ma_larga = ind["ma_larga"]
    ma_corta = ind["ma_corta"]
    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    retroceso = ind["retroceso"] > 0.5

    retroceso_prev = retroceso.shift(1).fillna(False)
    nueva_entrada = retroceso & (~retroceso_prev)

    entries = tendencia_alcista & nueva_entrada
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    ma_corta_vals = ma_corta.to_numpy()
    ma_larga_vals = ma_larga.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, n):
            if j > limite:
                exit_pos = limite
                break
            c = close_vals[j]
            if np.isnan(c):
                continue
            if not np.isnan(ma_corta_vals[j]) and c >= ma_corta_vals[j]:
                exit_pos = j
                break
            if not np.isnan(ma_larga_vals[j]) and c < ma_larga_vals[j]:
                exit_pos = j
                break
            if j == limite:
                exit_pos = limite
                break
        if exit_pos is None:
            exit_pos = limite
        exits.iloc[exit_pos] = True

    return entries, exits