import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "close_pos": (0.5, 0.85, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, atr_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # Rango verdadero de la barra actual
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado SOLO con barras previas (excluye el TR de la barra actual)
    atr = tr.shift(1).rolling(window=n_atr, min_periods=n_atr).mean()

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    bar_return = (close - open_) / open_.replace(0, np.nan)

    expansion_ratio = tr / atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["expansion_ratio"] = expansion_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    return out


def generate_signals(df, n_atr, atr_mult, close_pos, hold_bars):
    ind = indicators(df, n_atr, atr_mult, close_pos, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond = (
        (ind["expansion_ratio"] > atr_mult)
        & (ind["bar_return"] < 0)
        & (ind["close_position"] > close_pos)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    cond_vals = cond.values

    in_position = False
    entry_i = -1
    signal_high = np.nan
    signal_low = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                signal_high = high_vals[i]
                signal_low = low_vals[i]
        else:
            bars_held = i - entry_i
            exit_now = False
            if close_vals[i] > signal_high:
                exit_now = True
            elif close_vals[i] < signal_low:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                signal_high = np.nan
                signal_low = np.nan

    return entries, exits