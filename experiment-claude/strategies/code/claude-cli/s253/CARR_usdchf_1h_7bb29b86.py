import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_pre": (18, 23, "int"),
    "n_barras": (2, 8, "int"),
    "hold_bars": (1, 5, "int"),
    "umbral_min": (0.0, 0.15, "float"),
}


def indicators(df, hora_pre, n_barras, hold_bars, umbral_min):
    close = df["close"]
    low = df["low"]

    ret_acum = close.pct_change(n_barras) * 100.0

    min_n = low.rolling(n_barras).min()
    dist_al_minimo = (close - min_n) / min_n * 100.0

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_acum_pct"] = ret_acum
    out["dist_al_minimo_pct"] = dist_al_minimo
    out["hora"] = hora
    return out


def generate_signals(df, hora_pre, n_barras, hold_bars, umbral_min):
    ind = indicators(df, hora_pre, n_barras, hold_bars, umbral_min)

    es_hora_pre = ind["hora"] == hora_pre
    franco_apreciado = ind["ret_acum_pct"] < -umbral_min
    no_en_minimo = ind["dist_al_minimo_pct"] > umbral_min

    entries = es_hora_pre & franco_apreciado & no_en_minimo
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits.iloc[j] = True

    return entries, exits