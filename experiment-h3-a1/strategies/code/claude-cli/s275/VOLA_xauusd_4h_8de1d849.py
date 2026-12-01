import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "k": (1.2, 3.0, "float"),
    "regime_mult": (0.8, 1.5, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n, k, regime_mult, hold_max, stop_atr):
    tr = _true_range(df)
    # ATR_n excluyendo la barra actual: media de las n barras anteriores
    atr_n = tr.shift(1).rolling(window=n, min_periods=n).mean()
    # media de 4*n barras del propio ATR_n, también excluyendo la actual
    atr_regime = atr_n.shift(1).rolling(window=4 * n, min_periods=4 * n).mean()

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_n"] = atr_n
    out["atr_regime"] = atr_regime
    out["close_pos"] = close_pos
    out["expansion_ratio"] = tr / atr_n
    return out


def generate_signals(df, n, k, regime_mult, hold_max, stop_atr):
    ind = indicators(df, n, k, regime_mult, hold_max, stop_atr)
    tr = ind["tr"]
    atr_n = ind["atr_n"]
    atr_regime = ind["atr_regime"]
    close_pos = ind["close_pos"]

    valid = atr_n.notna() & atr_regime.notna() & close_pos.notna()

    cond_expansion = tr >= k * atr_n
    cond_sell_close = close_pos < 0.33
    cond_regime_filter = atr_n < regime_mult * atr_regime

    entry_signal = valid & cond_expansion & cond_sell_close & cond_regime_filter

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close = df["close"].values
    tr_vals = tr.values
    atr_vals = atr_n.values
    entry_signal_vals = entry_signal.values

    for i in range(n_bars):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
        else:
            bars_held = i - entry_idx
            atr_ref = atr_vals[i]

            normalized = (not np.isnan(tr_vals[i])) and (not np.isnan(atr_ref)) and (tr_vals[i] < atr_ref)
            max_hold_reached = bars_held >= hold_max
            stop_hit = (not np.isnan(atr_ref)) and (close[i] <= entry_price - stop_atr * atr_ref)

            if normalized or max_hold_reached or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits