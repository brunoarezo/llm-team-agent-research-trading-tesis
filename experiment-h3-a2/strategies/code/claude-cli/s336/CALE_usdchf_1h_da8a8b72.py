import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),
    "hora_entrada": (0, 23, "int"),
    "n_media": (5, 60, "int"),
    "hold_bars": (2, 48, "int"),
}


def indicators(df, dia_objetivo, hora_entrada, n_media, hold_bars):
    close = df["close"]
    media = close.rolling(window=n_media, min_periods=n_media).mean()
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["close_vs_media"] = close - media
    out["dia_semana"] = dia_semana
    out["hora"] = hora
    return out


def generate_signals(df, dia_objetivo, hora_entrada, n_media, hold_bars):
    close = df["close"]
    media = close.rolling(window=n_media, min_periods=n_media).mean()
    dia_semana = df.index.dayofweek
    hora = df.index.hour

    es_dia_objetivo = pd.Series(dia_semana == dia_objetivo, index=df.index)
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)
    estructura_favorable = close > media

    entries = es_dia_objetivo & es_hora_entrada & estructura_favorable
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits