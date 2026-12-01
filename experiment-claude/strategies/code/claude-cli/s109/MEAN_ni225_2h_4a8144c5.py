import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 12, "int"),
    "n_largo": (20, 80, "int"),
    "c": (0.4, 0.9, "float"),
    "pos_pct": (0.15, 0.45, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, n_corto, n_largo, c, pos_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)

    rv = rango.rolling(window=n_corto, min_periods=n_corto).sum()

    # Norma histórica: mediana de la suma de rango de n_corto barras,
    # calculada sobre una ventana de n_largo barras, sin mirar al futuro.
    norma = rv.rolling(window=n_largo, min_periods=n_largo).median()

    compresion = rv < (c * norma)

    rango_barra = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango_barra

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["norma"] = norma
    out["compresion"] = compresion.astype(float)
    out["pos_en_rango"] = pos_en_rango
    out["ratio_rv_norma"] = rv / norma

    return out


def generate_signals(df, n_corto, n_largo, c, pos_pct, hold_bars):
    ind = indicators(df, n_corto, n_largo, c, pos_pct, hold_bars)

    compresion = ind["compresion"] == 1.0
    pos_en_rango = ind["pos_en_rango"]

    tercio_inferior = pos_en_rango < pos_pct

    entries = compresion & tercio_inferior
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    rango_expandido = ind["rv"] > ind["norma"]
    rango_expandido = rango_expandido.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    rango_exp_arr = rango_expandido.to_numpy()

    for i in entry_idx:
        salida_tiempo = i + hold_bars
        salida_expansion = None
        limite = min(n, i + 1 + hold_bars)
        for j in range(i + 1, limite):
            if rango_exp_arr[j]:
                salida_expansion = j
                break
        if salida_expansion is not None:
            idx_salida = salida_expansion
        else:
            idx_salida = salida_tiempo
        if idx_salida < n:
            exits.iloc[idx_salida] = True

    return entries, exits