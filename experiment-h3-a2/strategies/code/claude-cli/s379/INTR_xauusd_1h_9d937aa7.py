import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (5, 9, "int"),
    "lookback_debilidad": (2, 8, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, lookback_debilidad, hold_bars):
    retorno_lookback = df["close"].pct_change(periods=lookback_debilidad)
    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["retorno_lookback"] = retorno_lookback
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, lookback_debilidad, hold_bars):
    ind = indicators(df, hora_entrada, lookback_debilidad, hold_bars)

    es_hora_entrada = ind["es_hora_entrada"].astype(bool)
    debilidad_previa = ind["retorno_lookback"] < 0

    entries = es_hora_entrada & debilidad_previa
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits