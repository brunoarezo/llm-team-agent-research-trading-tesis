import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_comp": (10, 60, "int"),
    "ratio_comp": (0.4, 0.9, "float"),
    "k_break": (0.0, 2.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, n_comp, ratio_comp, k_break, hold_max):
    n_atr = int(n_atr)
    n_comp = int(n_comp)
    hold_max = int(hold_max)

    tr = _true_range(df)
    atr_fast = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_slow = tr.rolling(window=4 * n_atr, min_periods=4 * n_atr).mean()

    atr_min_comp = atr_fast.rolling(window=n_comp, min_periods=n_comp).min()
    is_min_of_window = atr_fast <= atr_min_comp + 1e-12
    ratio_fast_slow = atr_fast / atr_slow.replace(0, np.nan)
    compression = is_min_of_window | (ratio_fast_slow < ratio_comp)

    # Máximo de las últimas n_comp barras CERRADAS, excluyendo la barra en curso.
    rolling_high_prev = df["close"].rolling(window=n_comp, min_periods=n_comp).max().shift(1)

    # Compresión activa en la barra ANTERIOR ya cerrada.
    compression_prev = compression.shift(1)

    breakout_threshold = rolling_high_prev + k_break * atr_fast
    breakout_strength = df["close"] - breakout_threshold

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast
    out["atr_slow"] = atr_slow
    out["ratio_fast_slow"] = ratio_fast_slow
    out["compression"] = compression.astype(float)
    out["compression_prev"] = compression_prev.astype(float)
    out["rolling_high_prev"] = rolling_high_prev
    out["breakout_threshold"] = breakout_threshold
    out["breakout_strength"] = breakout_strength
    return out


def generate_signals(df, n_atr, n_comp, ratio_comp, k_break, hold_max):
    n_atr = int(n_atr)
    n_comp = int(n_comp)
    hold_max = int(hold_max)

    ind = indicators(df, n_atr, n_comp, ratio_comp, k_break, hold_max)

    valid = ind["atr_fast"].notna() & ind["atr_slow"].notna() & ind["rolling_high_prev"].notna()

    raw_entry = (
        (ind["compression_prev"] > 0.5)
        & (df["close"] > ind["breakout_threshold"])
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    trailing_ref = np.nan  # máximo de ruptura registrado en la entrada
    close_vals = df["close"].values
    atr_vals = ind["atr_fast"].values
    entry_signal_vals = raw_entry.values
    high_prev_vals = ind["rolling_high_prev"].values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                trailing_ref = high_prev_vals[i]
        else:
            bars_in_trade += 1
            atr_i = atr_vals[i]
            stop_level = trailing_ref - 1.0 * atr_i if not np.isnan(atr_i) else np.nan
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_time = bars_in_trade >= hold_max

            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                trailing_ref = np.nan
            else:
                # el nivel de ruptura de referencia sigue el máximo previo mientras dure la posición
                if high_prev_vals[i] > trailing_ref:
                    trailing_ref = high_prev_vals[i]

    return entries, exits