import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "lookback": (2, 20, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, dia_entrada, lookback, hold_bars):
    ret_acum = df["close"].pct_change(lookback)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    es_primera_barra_dia = dow.ne(dow.shift(1))
    es_primera_barra_dia.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["ret_acum_lookback"] = ret_acum
    out["dow"] = dow
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(float)
    out["dia_objetivo"] = float(dia_entrada)
    return out


def generate_signals(df, dia_entrada, lookback, hold_bars):
    ind = indicators(df, dia_entrada, lookback, hold_bars)

    condicion_dia = ind["dow"] == dia_entrada
    primera_barra = ind["es_primera_barra_dia"] == 1.0
    debilitado = ind["ret_acum_lookback"] < 0

    entries = condicion_dia & primera_barra & debilitado
    entries = entries.fillna(False)

    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits