import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_ventana": (30, 150, "int"),
    "pct_entrada": (0.05, 0.35, "float"),
    "mult_salida": (1.2, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n_atr, min_periods=n_atr, adjust=False).mean()
    return atr


def indicators(df, n_atr, n_ventana, pct_entrada, mult_salida, hold_max):
    atr = _atr(df, n_atr)

    # Percentil del ATR actual dentro de la ventana móvil de las últimas
    # n_ventana barras (usando solo información pasada y presente).
    def _rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        return (x <= x[-1]).sum() / len(x)

    atr_percentil = atr.rolling(window=n_ventana, min_periods=n_ventana).apply(
        _rank_last, raw=True
    )

    vela_alcista = df["close"] > df["open"]

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_percentil": atr_percentil,
            "vela_alcista": vela_alcista.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, n_ventana, pct_entrada, mult_salida, hold_max):
    ind = indicators(df, n_atr, n_ventana, pct_entrada, mult_salida, hold_max)
    atr = ind["atr"]
    atr_percentil = ind["atr_percentil"]
    vela_alcista = ind["vela_alcista"] > 0.5

    contraccion = atr_percentil < pct_entrada
    entrada_bruta = (contraccion & vela_alcista).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    atr_arr = atr.to_numpy()
    entrada_arr = entrada_bruta.to_numpy()

    en_posicion = False
    atr_entrada = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entrada_arr[i] and not np.isnan(atr_arr[i]) and atr_arr[i] > 0:
                entries[i] = True
                en_posicion = True
                atr_entrada = atr_arr[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            expansion = (not np.isnan(atr_arr[i])) and (
                atr_arr[i] >= mult_salida * atr_entrada
            )
            tiempo_agotado = barras_en_posicion >= hold_max
            if expansion or tiempo_agotado:
                exits[i] = True
                en_posicion = False
                atr_entrada = np.nan
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits