import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_ret": (5, 20, "int"),
    "hora_entrada": (14, 17, "int"),
    "hora_salida": (8, 11, "int"),
    "max_barras_espera": (8, 20, "int"),
}


def indicators(df, lookback_ret, hora_entrada, hora_salida, max_barras_espera):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ret_acum = df["close"].pct_change(lookback_ret)

    es_viernes_entrada = ((dow == 4) & (hour == hora_entrada)).astype(int)
    es_lunes_salida = ((dow == 0) & (hour == hora_salida)).astype(int)

    out = pd.DataFrame(index=idx)
    out["ret_acum"] = ret_acum
    out["es_viernes_entrada"] = es_viernes_entrada
    out["es_lunes_salida"] = es_lunes_salida
    return out


def generate_signals(df, lookback_ret, hora_entrada, hora_salida, max_barras_espera):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ret_acum = df["close"].pct_change(lookback_ret)

    entries = (dow == 4) & (hour == hora_entrada) & (ret_acum < 0)
    entries = entries.fillna(False)

    lunes_salida = (dow == 0) & (hour == hora_salida)

    exits = pd.Series(False, index=idx)
    n = len(idx)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        limite = min(pos + max_barras_espera, n - 1)
        salida_asignada = None
        for j in range(pos + 1, limite + 1):
            if lunes_salida.iloc[j]:
                salida_asignada = j
                break
        if salida_asignada is None:
            salida_asignada = limite
        exits.iloc[salida_asignada] = True

    return entries, exits