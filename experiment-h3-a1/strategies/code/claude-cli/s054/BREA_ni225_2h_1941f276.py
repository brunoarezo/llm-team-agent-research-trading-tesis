import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (7, 25, "int"),
    "exit_n": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, donchian_n, atr_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de las últimas donchian_n barras, excluyendo la barra actual
    donchian_high = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)

    # Mínimo de las últimas exit_n barras para la salida, excluyendo la barra actual
    donchian_exit_low = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    # Rango verdadero y su media (ATR simple) sobre datos ya cerrados
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media del ATR sobre una ventana más amplia (4x) para medir expansión vs compresión
    atr_baseline = atr.rolling(4 * atr_n, min_periods=4 * atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_exit_low"] = donchian_exit_low
    out["atr"] = atr
    out["atr_baseline"] = atr_baseline
    out["expansion_ratio"] = atr / atr_baseline
    out["close"] = close
    return out


def generate_signals(df, donchian_n, atr_n, exit_n, hold_max):
    ind = indicators(df, donchian_n, atr_n, exit_n, hold_max)
    close = df["close"]

    valid = ind["donchian_high"].notna() & ind["atr"].notna() & ind["atr_baseline"].notna()

    breakout = close > ind["donchian_high"]
    expansion = ind["atr"] > ind["atr_baseline"]

    entries = (breakout & expansion & valid).fillna(False)

    exit_by_donchian = (close < ind["donchian_exit_low"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_donchian_arr = exit_by_donchian.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            time_exit = bars_in_trade >= hold_max
            if exit_donchian_arr[i] or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries.reindex(df.index).fillna(False)

    return entries, exits