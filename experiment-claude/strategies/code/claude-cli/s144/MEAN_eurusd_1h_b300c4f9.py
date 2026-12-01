import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),        # periodo de la media móvil de referencia
    "atr_n": (5, 30, "int"),        # periodo del ATR
    "k_entry": (0.5, 3.0, "float"), # desviación mínima (en ATRs) por debajo de la media para entrar
    "atr_pct": (0.05, 0.5, "float"),# cuantil bajo de ATR (sobre 200 barras) por debajo del cual se descarta la señal
    "max_hold": (5, 60, "int"),     # barras máximas en posición antes de forzar salida
}


def indicators(df, ma_n, atr_n, k_entry, atr_pct, max_hold):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_safe = atr.replace(0, np.nan)
    deviation = (sma - close) / atr_safe

    atr_threshold = atr.rolling(200, min_periods=200).quantile(atr_pct)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "deviation": deviation,
            "atr_threshold": atr_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, k_entry, atr_pct, max_hold):
    ind = indicators(df, ma_n, atr_n, k_entry, atr_pct, max_hold)

    sma = ind["sma"].to_numpy()
    atr = ind["atr"].to_numpy()
    deviation = ind["deviation"].to_numpy()
    atr_threshold = ind["atr_threshold"].to_numpy()
    close = df["close"].to_numpy()

    entry_cond = (deviation > k_entry) & (atr > atr_threshold)
    entry_cond = np.nan_to_num(entry_cond, nan=False).astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            reverted = (not np.isnan(sma[i])) and (close[i] >= sma[i])
            timed_out = bars_held >= max_hold
            if reverted or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s