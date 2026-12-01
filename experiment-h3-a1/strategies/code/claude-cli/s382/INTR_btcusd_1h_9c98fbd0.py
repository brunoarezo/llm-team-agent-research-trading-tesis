import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "hora_salida": (11, 16, "int"),
    "k": (2, 12, "int"),
    "hold_max": (6, 16, "int"),
}

def indicators(df, hora_entrada, hora_salida, k, hold_max):
    ret_acum = df["close"].pct_change(periods=k)
    hora = pd.Series(df.index.hour, index=df.index)
    out = pd.DataFrame(index=df.index)
    out["ret_acum_k"] = ret_acum
    out["hora"] = hora
    return out

def generate_signals(df, hora_entrada, hora_salida, k, hold_max):
    hora = pd.Series(df.index.hour, index=df.index)
    ret_acum = df["close"].pct_change(periods=k)

    es_hora_entrada = hora == hora_entrada
    condicion_entrada = ret_acum < 0

    entries = (es_hora_entrada & condicion_entrada).fillna(False)

    es_hora_salida = hora == hora_salida

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    es_hora_salida_arr = es_hora_salida.to_numpy()

    for i in entry_idx:
        limite = min(i + hold_max, n - 1)
        salida_encontrada = None
        for j in range(i + 1, limite + 1):
            if es_hora_salida_arr[j]:
                salida_encontrada = j
                break
        if salida_encontrada is None:
            salida_encontrada = limite
        exits.iloc[salida_encontrada] = True

    return entries, exits