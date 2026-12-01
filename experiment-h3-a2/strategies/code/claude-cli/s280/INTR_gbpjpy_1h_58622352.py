import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "ma_n": (10, 80, "int"),
    "atr_n": (5, 40, "int"),
    "pct_max": (0.5, 0.95, "float"),
    "hold_bars": (4, 14, "int"),
}


def indicators(df, hora_entrada, ma_n, atr_n, pct_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango_rel = np.where(
        (high - low) > 0,
        (close - low) / (high - low),
        0.5,
    )
    rango_rel = pd.Series(rango_rel, index=df.index)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_pct_rank = atr.rolling(500, min_periods=atr_n).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(
        {
            "rango_rel": rango_rel,
            "ma": ma,
            "atr": atr,
            "atr_pct_rank": atr_pct_rank,
            "es_hora_entrada": es_hora_entrada.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ma_n, atr_n, pct_max, hold_bars):
    ind = indicators(df, hora_entrada, ma_n, atr_n, pct_max, hold_bars)
    close = df["close"]

    cierre_debil = ind["rango_rel"] < 0.5
    sobre_media = close > ind["ma"]
    volatilidad_ok = ind["atr_pct_rank"] < pct_max
    es_hora = ind["es_hora_entrada"] > 0.5

    entries = (
        es_hora
        & cierre_debil
        & sobre_media
        & volatilidad_ok
        & ind["ma"].notna()
        & ind["atr_pct_rank"].notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.to_numpy()]
    exit_positions = entry_positions + hold_bars

    exits = np.zeros(n, dtype=bool)
    valid = exit_positions < n
    exits[exit_positions[valid]] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits