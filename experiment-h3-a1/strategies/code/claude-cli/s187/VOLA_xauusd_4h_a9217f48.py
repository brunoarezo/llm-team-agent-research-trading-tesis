import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_k": (1.1, 3.0, "float"),
    "vol_k": (0.5, 1.5, "float"),
    "close_pos_k": (0.15, 0.5, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_n, exp_k, vol_k, close_pos_k, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero de la barra actual (usa solo datos hasta el cierre de esa barra)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR y volumen de tics medios de las atr_n barras PREVIAS a la actual (excluye la barra actual)
    atr_prev = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()
    vol_mean_prev = volume.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    atr_prev_safe = atr_prev.replace(0.0, np.nan)
    vol_mean_prev_safe = vol_mean_prev.replace(0.0, np.nan)

    range_ratio = tr / atr_prev_safe
    vol_ratio = volume / vol_mean_prev_safe

    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range  # 0 = cierre en el mínimo, 1 = cierre en el máximo

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_prev": atr_prev,
            "vol_mean_prev": vol_mean_prev,
            "range_ratio": range_ratio,
            "vol_ratio": vol_ratio,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_k, vol_k, close_pos_k, hold_bars):
    ind = indicators(df, atr_n, exp_k, vol_k, close_pos_k, hold_bars)

    entries = (
        (ind["range_ratio"] > exp_k)
        & (ind["vol_ratio"] < vol_k)
        & (ind["close_position"] < close_pos_k)
    )
    entries = entries.fillna(False)

    n = len(df)
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    entries_vals = entries.to_numpy()

    exits_vals = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries_vals)[0]
    for i in entry_positions:
        signal_high = high_vals[i]
        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j
        for j in range(i + 1, max_j + 1):
            if close_vals[j] > signal_high:
                exit_j = j
                break
        exits_vals[exit_j] = True

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits