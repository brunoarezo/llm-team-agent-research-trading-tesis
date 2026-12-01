import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 60, "int"),        # periodo de la SMA de referencia y del lookback de "planitud"
    "k": (0.5, 4.0, "float"),    # multiplicador de ATR para la banda inferior de entrada
    "atr_n": (5, 30, "int"),     # periodo del ATR (True Range)
    "flat_k": (0.1, 2.0, "float"),  # umbral (en ATR) para considerar la SMA larga "plana"
    "hold_max": (5, 60, "int"),  # barras máximas en posición antes de forzar la salida
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n, k, atr_n, flat_k, hold_max):
    # hold_max no participa de los indicadores continuos: solo condiciona
    # (en generate_signals) cuánto tiempo puede durar una posición abierta.
    close = df["close"]

    sma = close.rolling(window=n, min_periods=n).mean()
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    sma_shift = sma.shift(n)
    flat_measure = (sma - sma_shift).abs()

    lower_band = sma - k * atr
    flat_threshold = flat_k * atr
    deviation = close - sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["deviation"] = deviation
    out["lower_band"] = lower_band
    out["flat_measure"] = flat_measure
    out["flat_threshold"] = flat_threshold
    return out


def generate_signals(df, n, k, atr_n, flat_k, hold_max):
    ind = indicators(df, n, k, atr_n, flat_k, hold_max)

    close = df["close"].to_numpy(dtype=float, copy=True)
    sma = ind["sma"].to_numpy(dtype=float, copy=True)

    cond_below = (close < ind["lower_band"].to_numpy(dtype=float, copy=True))
    cond_flat = (
        ind["flat_measure"].to_numpy(dtype=float, copy=True)
        < ind["flat_threshold"].to_numpy(dtype=float, copy=True)
    )

    valid = (
        ~ind["sma"].isna().to_numpy()
        & ~ind["atr"].isna().to_numpy()
        & ~ind["flat_measure"].isna().to_numpy()
    )

    raw_entry = cond_below & cond_flat & valid

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n_bars):
        if not valid[i]:
            continue

        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            reverted = close[i] >= sma[i]
            timed_out = bars_since_entry >= hold_max
            if reverted or timed_out:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits