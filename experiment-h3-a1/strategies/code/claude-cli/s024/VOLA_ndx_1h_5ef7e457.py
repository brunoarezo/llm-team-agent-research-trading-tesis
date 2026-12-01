import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.2, 3.5, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "max_bars": (3, 30, "int"),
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


def indicators(df, n, k, close_pos, max_bars):
    tr = _true_range(df)
    # ATR calculado hasta la barra anterior (excluye la barra actual)
    atr_n = tr.rolling(window=n, min_periods=n).mean().shift(1)

    rng = df["high"] - df["low"]
    close_position = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    vol_avg_n = df["volume"].rolling(window=n, min_periods=n).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_n"] = atr_n
    out["tr_ratio"] = tr / atr_n
    out["close_position"] = close_position
    out["volume"] = df["volume"]
    out["vol_avg_n"] = vol_avg_n
    out["vol_ratio"] = df["volume"] / vol_avg_n
    return out


def generate_signals(df, n, k, close_pos, max_bars):
    ind = indicators(df, n, k, close_pos, max_bars)

    tr = ind["true_range"]
    atr_n = ind["atr_n"]
    close_position = ind["close_position"]
    vol_ratio = ind["vol_ratio"]

    # Condiciones evaluadas sobre la barra recién cerrada
    cond_expansion = tr > (k * atr_n)
    cond_close_low = close_position < close_pos
    cond_vol = vol_ratio > 1.0

    raw_signal = cond_expansion & cond_close_low & cond_vol
    raw_signal = raw_signal.fillna(False)

    # Se entra en la apertura de la barra siguiente a la que generó la señal
    entry_signal = raw_signal.shift(1).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    tr_vals = tr.values
    atr_vals = atr_n.values
    entry_sig_vals = entry_signal.values

    in_position = False
    entry_idx = -1
    entry_bar_high = np.nan

    for i in range(n_bars):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_bar_high = high[i]
        else:
            bars_held = i - entry_idx
            atr_ref = atr_vals[i]
            normalized = (not np.isnan(atr_ref)) and (not np.isnan(tr_vals[i])) and (tr_vals[i] < atr_ref)
            broke_high = df["close"].values[i] > entry_bar_high
            forced_exit = bars_held >= max_bars

            if normalized or broke_high or forced_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_bar_high = np.nan

    return entries, exits