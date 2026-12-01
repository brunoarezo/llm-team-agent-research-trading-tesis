import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (2, 6, "int"),
    "n_corta": (5, 30, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "n_larga": (50, 250, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_seq, n_corta, k_desv, n_larga, hold_max):
    close = df["close"]

    sma_corta = close.rolling(n_corta).mean()
    ret = close.pct_change()
    std_ret_corta = ret.rolling(n_corta).std()
    # banda inferior de la media corta expresada en precio, usando la
    # desviación típica de los retornos escalada por el nivel de la media
    banda_inferior = sma_corta * (1 - k_desv * std_ret_corta)

    sma_larga = close.rolling(n_larga).mean()

    # conteo de cierres consecutivos por debajo del cierre previo,
    # calculado solo con información pasada/actual
    baja = (close < close.shift(1)).astype(int)
    racha_bajista = baja.groupby((baja != baja.shift(1)).cumsum()).cumsum()
    racha_bajista = racha_bajista.where(baja == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["sma_corta"] = sma_corta
    out["std_ret_corta"] = std_ret_corta
    out["banda_inferior"] = banda_inferior
    out["sma_larga"] = sma_larga
    out["racha_bajista"] = racha_bajista
    return out


def generate_signals(df, n_seq, n_corta, k_desv, n_larga, hold_max):
    close = df["close"]
    ind = indicators(df, n_seq, n_corta, k_desv, n_larga, hold_max)

    cond_secuencia = ind["racha_bajista"] >= n_seq
    cond_sobreextension = close < ind["banda_inferior"]
    cond_tendencia = close > ind["sma_larga"]

    entry_signal = cond_secuencia & cond_sobreextension & cond_tendencia
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    sma_corta = ind["sma_corta"]

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            recupero_media = (
                not pd.isna(sma_corta.iloc[i]) and close.iloc[i] >= sma_corta.iloc[i]
            )
            tiempo_agotado = bars_in_pos >= hold_max
            if recupero_media or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits