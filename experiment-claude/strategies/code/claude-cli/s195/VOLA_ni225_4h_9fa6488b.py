import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.0, 3.0, "float"),
    "profit_mult": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def _compute_core(df, atr_n, exp_mult):
    rng = df["high"] - df["low"]
    atr = rng.rolling(window=atr_n, min_periods=atr_n).mean()
    # ATR conocido en t es el calculado con barras hasta t-1 (sin usar la barra actual)
    atr_prev = atr.shift(1)

    is_exp_down = (rng > exp_mult * atr_prev) & (df["close"] < df["open"])
    exp_count_3 = is_exp_down.astype(float).rolling(window=3, min_periods=1).sum()

    return rng, atr, atr_prev, is_exp_down, exp_count_3


def indicators(df, atr_n, exp_mult, profit_mult, hold_max):
    rng, atr, atr_prev, is_exp_down, exp_count_3 = _compute_core(df, atr_n, exp_mult)

    low = df["low"]
    exp_prev1 = is_exp_down.shift(1).fillna(False).astype(bool)
    exp_prev2 = is_exp_down.shift(2).fillna(False).astype(bool)
    low_prev1 = low.shift(1)
    low_prev2 = low.shift(2)

    no_new_low_vs_prev1 = (low >= low_prev1).astype(float)
    no_new_low_vs_prev2 = (low >= low_prev2).astype(float)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["is_exp_down"] = is_exp_down.astype(float)
    out["exp_count_3"] = exp_count_3
    out["exp_prev1"] = exp_prev1.astype(float)
    out["exp_prev2"] = exp_prev2.astype(float)
    out["no_new_low_vs_prev1"] = no_new_low_vs_prev1
    out["no_new_low_vs_prev2"] = no_new_low_vs_prev2
    return out


def generate_signals(df, atr_n, exp_mult, profit_mult, hold_max):
    rng, atr, atr_prev, is_exp_down, exp_count_3 = _compute_core(df, atr_n, exp_mult)

    low = df["low"]
    close = df["close"]

    exp_prev1 = is_exp_down.shift(1).fillna(False).astype(bool)
    exp_prev2 = is_exp_down.shift(2).fillna(False).astype(bool)
    low_prev1 = low.shift(1)
    low_prev2 = low.shift(2)

    # La barra actual es la "segunda" expansion bajista; la "primera" pudo
    # ocurrir en t-1 o t-2 (dos expansiones dentro de las ultimas 3 barras).
    # Agotamiento: el minimo actual no perfora el minimo de esa primera
    # expansion (comparacion explicita entre las dos barras de expansion,
    # no simplemente contra la barra inmediatamente anterior).
    case_a = exp_prev1 & (low >= low_prev1)
    case_b = exp_prev2 & (low >= low_prev2)

    raw_signal = is_exp_down & (case_a | case_b) & atr_prev.notna()
    raw_signal = raw_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_prev_vals = atr_prev.values
    raw_sig_vals = raw_signal.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    n = len(df)
    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target = entry_price + profit_mult * entry_atr
            if close_vals[i] >= target or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and raw_sig_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_prev_vals[i]
            bars_in_trade = 0

    return entries, exits