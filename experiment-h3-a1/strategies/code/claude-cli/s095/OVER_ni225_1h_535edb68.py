import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 16, "int"),
    "hora_salida": (0, 2, "int"),
    "filtro_n": (2, 15, "int"),
    "max_hold": (15, 30, "int"),
}


def indicators(df, hora_entrada, hora_salida, filtro_n, max_hold):
    close = df["close"]
    ref_close = close.shift(filtro_n)
    momentum = close - ref_close

    hours = df.index.hour
    es_hora_entrada = pd.Series(hours == hora_entrada, index=df.index)
    es_hora_salida = pd.Series(hours == hora_salida, index=df.index)

    out = pd.DataFrame(
        {
            "close": close,
            "ref_close": ref_close,
            "momentum": momentum,
            "es_hora_entrada": es_hora_entrada.astype(float),
            "es_hora_salida": es_hora_salida.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, filtro_n, max_hold):
    close = df["close"]
    ref_close = close.shift(filtro_n)

    hours = df.index.hour
    es_hora_entrada = (hours == hora_entrada)
    es_hora_salida = (hours == hora_salida)

    filtro_no_bajista = close > ref_close

    entries = pd.Series(es_hora_entrada & filtro_no_bajista.to_numpy(), index=df.index)
    entries = entries.fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    entry_idx = np.flatnonzero(entries.to_numpy())
    es_hora_salida_arr = es_hora_salida if isinstance(es_hora_salida, np.ndarray) else es_hora_salida.to_numpy()

    for i in entry_idx:
        limite = min(i + max_hold, n - 1)
        salida_encontrada = None
        for j in range(i + 1, limite + 1):
            if es_hora_salida_arr[j]:
                salida_encontrada = j
                break
        if salida_encontrada is None:
            salida_encontrada = limite
        exits[salida_encontrada] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits