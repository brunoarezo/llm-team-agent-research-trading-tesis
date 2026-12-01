import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 28, "int"),
    "n_perc": (60, 250, "int"),
    "pct_comp": (0.15, 0.40, "float"),
    "n_ruptura": (10, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_atr, n_perc, pct_comp, n_ruptura, hold_max):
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

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_rel = atr / close

    # Percentil histórico (usando solo información pasada) del ATR relativo:
    # para cada barra, qué fracción de los últimos n_perc valores de atr_rel
    # (incluida la barra actual) son menores o iguales al valor actual.
    atr_rel_percentile = atr_rel.rolling(window=n_perc, min_periods=n_perc).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    rolling_high_prev = high.shift(1).rolling(window=n_ruptura, min_periods=n_ruptura).max()
    rolling_low_prev = low.shift(1).rolling(window=n_ruptura, min_periods=n_ruptura).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["atr_rel_percentile"] = atr_rel_percentile
    out["rolling_high_prev"] = rolling_high_prev
    out["rolling_low_prev"] = rolling_low_prev
    return out


def generate_signals(df, n_atr, n_perc, pct_comp, n_ruptura, hold_max):
    ind = indicators(df, n_atr, n_perc, pct_comp, n_ruptura, hold_max)

    close = df["close"]

    compresion = ind["atr_rel_percentile"] <= pct_comp
    ruptura_alcista = close > ind["rolling_high_prev"]

    entries = (compresion & ruptura_alcista).fillna(False)
    entries = entries.astype(bool)

    ruptura_bajista = (close < ind["rolling_low_prev"]).fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    exit_break = ruptura_bajista.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exit_break[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits