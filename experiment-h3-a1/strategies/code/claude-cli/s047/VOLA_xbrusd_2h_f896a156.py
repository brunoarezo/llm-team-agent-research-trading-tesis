import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_r": (1.2, 3.5, "float"),
    "pos_c": (0.4, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, mult_r, pos_c, hold_bars):
    true_range = _true_range(df)
    atr = true_range.rolling(window=n_atr, min_periods=n_atr).mean()

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["rango_vs_atr"] = true_range / atr.replace(0, np.nan)
    out["close_pos"] = close_pos
    out["bajista"] = (df["close"] < df["open"]).astype(float)
    out["signal_high"] = df["high"]
    return out


def generate_signals(df, n_atr, mult_r, pos_c, hold_bars):
    ind = indicators(df, n_atr, mult_r, pos_c, hold_bars)

    is_expansion = ind["rango_vs_atr"] > mult_r
    is_bearish = df["close"] < df["open"]
    is_recovered = ind["close_pos"] > pos_c

    raw_signal = (is_expansion & is_bearish & is_recovered).fillna(False)

    # La entrada se ejecuta en la barra siguiente al cierre de la barra señal
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = ind["signal_high"]
    entry_idx = np.flatnonzero(entries.to_numpy())

    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()
    signal_high_vals = signal_high.to_numpy()

    for i in entry_idx:
        # el máximo de la barra señal es el de la barra previa a la entrada
        ref_high = signal_high_vals[i - 1] if i - 1 >= 0 else np.nan
        exit_idx = None
        limit = min(i + hold_bars, n - 1)
        for j in range(i, limit + 1):
            if j == i:
                continue
            if not np.isnan(ref_high) and close_vals[j] > ref_high:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = limit
        exits.iloc[exit_idx] = True

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits