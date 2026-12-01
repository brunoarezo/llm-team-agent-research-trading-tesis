import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "rango_mult": (0.5, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_entrada, rango_mult, atr_n, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    rolling_low = df["low"].rolling(window=atr_n, min_periods=atr_n).min()

    hora = df.index.hour
    ventana_asiatica = (hora >= hora_entrada) & (hora < hora_entrada + 1)

    prev_tr = tr.shift(1)
    prev_atr = atr.shift(1)
    prev_close = df["close"].shift(1)
    prev_rolling_low = rolling_low.shift(1)

    sin_expansion = prev_tr < (rango_mult * prev_atr)
    sobre_minimo = prev_close > prev_rolling_low

    stop_min_2barras = df["low"].shift(1).rolling(window=2, min_periods=2).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["rolling_low"] = rolling_low
    out["ventana_asiatica"] = ventana_asiatica.astype(int)
    out["prev_tr"] = prev_tr
    out["prev_atr"] = prev_atr
    out["prev_close"] = prev_close
    out["sin_expansion"] = sin_expansion.astype(float)
    out["sobre_minimo"] = sobre_minimo.astype(float)
    out["stop_min_2barras"] = stop_min_2barras

    return out


def generate_signals(df, hora_entrada, rango_mult, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, rango_mult, atr_n, hold_bars)

    hora = df.index.hour
    ventana_asiatica = (hora >= hora_entrada) & (hora < hora_entrada + 1)

    cond_entrada = (
        ventana_asiatica
        & ind["sin_expansion"].fillna(0).astype(bool)
        & ind["sobre_minimo"].fillna(0).astype(bool)
        & ind["atr"].notna()
        & ind["rolling_low"].notna()
    )

    entries = cond_entrada.fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    stop_level = ind["stop_min_2barras"]

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        stop_price = stop_level.iloc[pos]
        exit_pos = min(pos + hold_bars, n - 1)

        if not np.isnan(stop_price):
            for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
                if df["close"].iloc[j] < stop_price:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits