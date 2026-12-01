import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_previa": (14, 16, "int"),
    "n_barras": (2, 8, "int"),
    "umbral_desplaz": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 3, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_previa, n_barras, umbral_desplaz, atr_n, hold_bars):
    close = df["close"]

    atr = _atr(df, atr_n)

    # Retorno acumulado de las ultimas n_barras barras, usando solo datos hasta la barra actual.
    ret_acum = close - close.shift(n_barras)

    hour = df.index.hour
    minute = df.index.minute
    es_hora_previa = (hour == hora_previa) & (minute == 30)

    desplaz_norm = ret_acum / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_acum"] = ret_acum
    out["desplaz_norm"] = desplaz_norm
    out["es_hora_previa"] = es_hora_previa.astype(float)
    out["umbral_desplaz"] = float(umbral_desplaz)

    return out


def generate_signals(df, hora_previa, n_barras, umbral_desplaz, atr_n, hold_bars):
    ind = indicators(df, hora_previa, n_barras, umbral_desplaz, atr_n, hold_bars)

    es_hora_previa = ind["es_hora_previa"] > 0.5
    desplaz_norm = ind["desplaz_norm"]

    cond_desplaz = (desplaz_norm > 0) & (desplaz_norm > umbral_desplaz)

    entries = (es_hora_previa & cond_desplaz).fillna(False)

    entry_positions = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions = exit_positions[valid]

    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits