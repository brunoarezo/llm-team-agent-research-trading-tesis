import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_inicio": (16, 22, "int"),
    "ventana_largo": (2, 6, "int"),
    "lookback": (10, 50, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, ventana_inicio, ventana_largo, lookback, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    median_range = true_range.rolling(window=lookback, min_periods=lookback).median()

    hour = df.index.hour
    ventana_fin = (ventana_inicio + ventana_largo) % 24
    if ventana_fin > ventana_inicio:
        en_ventana = (hour >= ventana_inicio) & (hour < ventana_fin)
    else:
        en_ventana = (hour >= ventana_inicio) | (hour < ventana_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    desplazamiento_adverso = (close < open_).astype(int)
    barra_iliquida = (true_range < median_range).astype(int)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["median_range"] = median_range
    out["en_ventana"] = en_ventana.astype(int)
    out["desplazamiento_adverso_prev"] = desplazamiento_adverso.shift(1)
    out["barra_iliquida_prev"] = barra_iliquida.shift(1)

    return out


def generate_signals(df, ventana_inicio, ventana_largo, lookback, hold_bars):
    ind = indicators(df, ventana_inicio, ventana_largo, lookback, hold_bars)

    cond_ventana = ind["en_ventana"].fillna(0).astype(bool)
    cond_adverso = ind["desplazamiento_adverso_prev"].fillna(0).astype(bool)
    cond_iliquida = ind["barra_iliquida_prev"].fillna(0).astype(bool)

    entries = (cond_ventana & cond_adverso & cond_iliquida).fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits