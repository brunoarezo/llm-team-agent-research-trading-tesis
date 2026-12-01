import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "periodo_ma": (5, 30, "int"),
    "barras_salida": (2, 48, "int"),
}


def indicators(df, dia_semana, hora_entrada, periodo_ma, barras_salida):
    close = df["close"]
    ma = close.rolling(window=periodo_ma, min_periods=periodo_ma).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["close_above_ma"] = (close > ma).astype(float)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)

    return out


def generate_signals(df, dia_semana, hora_entrada, periodo_ma, barras_salida):
    close = df["close"]
    ma = close.rolling(window=periodo_ma, min_periods=periodo_ma).mean()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Filtro de estructura: cierre de la barra previa por encima de la MA
    structure_ok = (close.shift(1) > ma.shift(1))

    is_target_slot = (dow == dia_semana) & (hour == hora_entrada)

    entries = (is_target_slot & structure_ok).fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + barras_salida
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits