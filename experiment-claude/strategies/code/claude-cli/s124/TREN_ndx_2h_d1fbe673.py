import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (20, 80, "int"),
    "ma_lenta": (60, 150, "int"),
    "ma_salida": (10, 45, "int"),
    "stop_atr": (1.5, 5.0, "float"),
    "atr_period": (10, 40, "int"),
}


def indicators(df, canal_n, ma_lenta, ma_salida, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de los `canal_n` highs anteriores, excluyendo la barra actual.
    canal_max = high.shift(1).rolling(canal_n).max()

    sma_lenta = close.rolling(ma_lenta).mean()
    sma_salida = close.rolling(ma_salida).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    out = pd.DataFrame(
        {
            "canal_max": canal_max,
            "sma_lenta": sma_lenta,
            "sma_salida": sma_salida,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_n, ma_lenta, ma_salida, stop_atr, atr_period):
    ind = indicators(df, canal_n, ma_lenta, ma_salida, stop_atr, atr_period)

    close = df["close"]
    high = df["high"]
    canal_max = ind["canal_max"]
    sma_lenta = ind["sma_lenta"]
    sma_salida = ind["sma_salida"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_high_since_entry = -np.inf

    for i in range(n):
        c = close.iloc[i]
        h = high.iloc[i]
        cm = canal_max.iloc[i]
        sl = sma_lenta.iloc[i]
        ss = sma_salida.iloc[i]
        a = atr.iloc[i]

        if not in_position:
            if pd.notna(cm) and pd.notna(sl) and c > cm and c > sl:
                entries.iloc[i] = True
                in_position = True
                max_high_since_entry = h
        else:
            if h > max_high_since_entry:
                max_high_since_entry = h

            exit_ma = pd.notna(ss) and c < ss
            exit_stop = pd.notna(a) and c < (max_high_since_entry - stop_atr * a)

            if exit_ma or exit_stop:
                exits.iloc[i] = True
                in_position = False
                max_high_since_entry = -np.inf

    return entries, exits