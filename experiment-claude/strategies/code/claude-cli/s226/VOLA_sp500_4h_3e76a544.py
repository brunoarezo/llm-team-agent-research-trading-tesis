import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_exp": (1.0, 3.0, "float"),
    "k_tic": (0.5, 1.5, "float"),
    "hold_bars": (2, 15, "int"),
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


def indicators(df, atr_n, k_exp, k_tic, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    vol_avg = df["volume"].rolling(atr_n, min_periods=atr_n).mean()

    tr_prev = tr.shift(1)
    atr_prev = atr.shift(1)
    low_prev = df["low"].shift(1)

    expansion_prev = tr_prev > (k_exp * atr_prev)
    contraction_now = (tr < tr_prev) & (df["volume"] < (k_tic * vol_avg))
    no_new_low = df["close"] > low_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["vol_avg"] = vol_avg
    out["tr_prev"] = tr_prev
    out["atr_prev"] = atr_prev
    out["expansion_prev"] = expansion_prev
    out["contraction_now"] = contraction_now
    out["no_new_low"] = no_new_low
    out["low_prev"] = low_prev
    return out


def generate_signals(df, atr_n, k_exp, k_tic, hold_bars):
    ind = indicators(df, atr_n, k_exp, k_tic, hold_bars)

    entries = (
        ind["expansion_prev"]
        & ind["contraction_now"]
        & ind["no_new_low"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    tr = ind["tr"]
    atr = ind["atr"]
    low_prev = ind["low_prev"]

    # Umbral de contraccion normalizada para la condicion de salida temprana
    contracted = (tr < (k_tic * atr)).fillna(False)
    contracted_2 = (contracted & contracted.shift(1).fillna(False))

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = df["close"].to_numpy()
    contracted2_vals = contracted_2.to_numpy()
    exit_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        stop_level = low_prev.iloc[i - 1] if i - 1 >= 0 else np.nan
        # nivel de stop: minimo de la barra de expansion (la barra anterior a la anterior,
        # ya que "barra de expansion" es la que precede a la barra de confirmacion/entrada)
        stop_price = low_prev.iloc[i]

        exit_j = None
        j = i + 1
        while j < n:
            # stop duro: cierre por debajo del minimo de la barra de expansion
            if not np.isnan(stop_price) and close_vals[j] < stop_price:
                exit_j = j
                break
            # doble contraccion consecutiva ya evaluada sobre barras cerradas hasta j
            if contracted2_vals[j]:
                exit_j = j
                break
            if (j - i) >= hold_bars:
                exit_j = j
                break
            j += 1

        if exit_j is None:
            exit_j = n - 1

        exit_arr[exit_j] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits