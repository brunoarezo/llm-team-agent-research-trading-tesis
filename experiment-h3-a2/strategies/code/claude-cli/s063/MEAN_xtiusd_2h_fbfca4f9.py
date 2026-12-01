import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tendencia_n": (10, 60, "int"),
    "k_bajistas": (2, 8, "int"),
    "retroceso_atr": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
    "atr_periodo": (7, 21, "int"),
}


def indicators(df, tendencia_n, k_bajistas, retroceso_atr, hold_max, atr_periodo):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(tendencia_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    # Máximo previo de las últimas tendencia_n barras, sin incluir la barra actual
    max_previo = high.shift(1).rolling(tendencia_n).max()

    retroceso_abs = max_previo - close
    retroceso_umbral = retroceso_atr * atr

    bajista = close < close.shift(1)
    racha_bajista = bajista.rolling(k_bajistas).sum()

    # Máximo de las k_bajistas barras previas a la entrada (excluyendo la actual)
    max_k_prev = high.shift(1).rolling(k_bajistas).max()

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["max_previo"] = max_previo
    out["retroceso_abs"] = retroceso_abs
    out["retroceso_umbral"] = retroceso_umbral
    out["racha_bajista"] = racha_bajista
    out["max_k_prev"] = max_k_prev
    return out


def generate_signals(df, tendencia_n, k_bajistas, retroceso_atr, hold_max, atr_periodo):
    close = df["close"]
    ind = indicators(df, tendencia_n, k_bajistas, retroceso_atr, hold_max, atr_periodo)

    estructura_alcista = close > ind["sma_tendencia"]
    racha_completa = ind["racha_bajista"] >= k_bajistas
    retroceso_grande = ind["retroceso_abs"] > ind["retroceso_umbral"]

    valid = ind["sma_tendencia"].notna() & ind["atr"].notna() & ind["max_previo"].notna() & ind["max_k_prev"].notna()

    entries = estructura_alcista & (racha_completa | retroceso_grande) & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    max_k_prev_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                max_k_prev_at_entry = ind["max_k_prev"].iloc[i]
            continue

        bars_held = i - entry_idx
        c = close.iloc[i]

        exit_by_reclaim = (not np.isnan(max_k_prev_at_entry)) and (c > max_k_prev_at_entry)
        exit_by_time = bars_held >= hold_max
        sma_val = ind["sma_tendencia"].iloc[i]
        exit_by_trend_loss = (not np.isnan(sma_val)) and (c < sma_val)

        if exit_by_reclaim or exit_by_time or exit_by_trend_loss:
            exits.iloc[i] = True
            in_position = False
            entry_idx = -1
            max_k_prev_at_entry = np.nan

    return entries, exits