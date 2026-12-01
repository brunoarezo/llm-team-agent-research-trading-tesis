import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 8, "int"),
    "ma_n": (20, 100, "int"),
    "atr_mult": (0.8, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, ma_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["true_range"] = tr
    out["atr20"] = atr20
    out["es_hora_entrada"] = es_hora_entrada
    out["close_sobre_sma"] = close > sma
    out["tr_bajo_umbral"] = tr < (atr_mult * atr20)
    return out


def generate_signals(df, hora_entrada, ma_n, atr_mult, hold_bars):
    ind = indicators(df, hora_entrada, ma_n, atr_mult, hold_bars)
    close = df["close"]

    prev_close_sobre_sma = ind["close_sobre_sma"].shift(1)
    prev_tr_bajo_umbral = ind["tr_bajo_umbral"].shift(1)
    es_hora = ind["es_hora_entrada"]

    entries = (
        es_hora.fillna(False)
        & prev_close_sobre_sma.fillna(False)
        & prev_tr_bajo_umbral.fillna(False)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = df["low"].to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_low = low_arr[i]
        target = min(i + hold_bars, n - 1)
        exit_pos = target
        for j in range(i + 1, target + 1):
            if close_arr[j] < entry_low:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits