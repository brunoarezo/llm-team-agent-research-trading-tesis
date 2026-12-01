import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "c_atr": (0.5, 3.0, "float"),
    "H": (2, 20, "int"),
}


def indicators(df, atr_periodo, c_atr, H):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    bajista = close < open_

    bajista_1 = bajista.shift(1)
    bajista_2 = bajista.shift(2)
    tres_bajistas = bajista & bajista_1 & bajista_2

    caida_acumulada = close.shift(2) - close

    vol_actual = volume
    vol_prev = volume.shift(1)
    agotamiento = vol_actual - vol_prev

    max_tres_barras = pd.concat(
        [high, high.shift(1), high.shift(2)], axis=1
    ).max(axis=1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "tres_bajistas": tres_bajistas.astype(float),
            "caida_acumulada": caida_acumulada,
            "umbral_caida": c_atr * atr,
            "agotamiento_vol": agotamiento,
            "max_tres_barras": max_tres_barras,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_periodo, c_atr, H):
    ind = indicators(df, atr_periodo, c_atr, H)

    open_ = df["open"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    bajista = close < open_
    tres_bajistas = bajista & bajista.shift(1) & bajista.shift(2)

    caida_ok = ind["caida_acumulada"] > ind["umbral_caida"]

    vol_actual = volume
    vol_prev = volume.shift(1)
    agotamiento_ok = vol_actual < vol_prev

    señal_bruta = tres_bajistas & caida_ok & agotamiento_ok

    # Se opera en la apertura de la barra siguiente: la señal calculada en t
    # se traslada a la entrada efectiva en t+1.
    entries = señal_bruta.shift(1).fillna(False)

    max_tres_barras = ind["max_tres_barras"].shift(1)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entries.to_numpy())
    max_arr = max_tres_barras.to_numpy()
    close_arr = close.to_numpy()

    for i in idx_entradas:
        nivel_salida = max_arr[i]
        limite = min(i + H, n - 1)
        salida_idx = None
        for j in range(i, limite + 1):
            if not np.isnan(nivel_salida) and close_arr[j] > nivel_salida:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits