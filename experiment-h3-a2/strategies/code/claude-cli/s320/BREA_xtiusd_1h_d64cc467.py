import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 40, "int"),
    "n_atr": (10, 30, "int"),
    "mult_exp": (1.0, 2.5, "float"),
    "hold_bars": (5, 40, "int"),
    "vol_mult": (0.8, 1.5, "float"),
}


def indicators(df, n_break, n_atr, mult_exp, hold_bars, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR desplazado una barra: no usa el TR de la barra actual.
    atr = tr.rolling(n_atr).mean().shift(1)

    # Máximo/mínimo de las n_break barras previas, excluyendo la actual.
    roll_high = high.shift(1).rolling(n_break).max()
    roll_low = low.shift(1).rolling(n_break).min()

    # Volumen medio de las n_atr barras previas, excluyendo la actual.
    vol_avg = volume.shift(1).rolling(n_atr).mean()

    expansion_threshold = mult_exp * atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["vol_avg"] = vol_avg
    out["expansion_threshold"] = expansion_threshold
    out["breakout_up"] = close > roll_high
    out["breakout_down"] = close < roll_low
    out["expansion"] = tr > expansion_threshold
    out["vol_confirm"] = volume > (vol_mult * vol_avg)
    return out


def generate_signals(df, n_break, n_atr, mult_exp, hold_bars, vol_mult):
    ind = indicators(df, n_break, n_atr, mult_exp, hold_bars, vol_mult)
    close = df["close"]

    entries = (
        ind["breakout_up"]
        & ind["expansion"]
        & ind["vol_confirm"]
        & ind["atr"].notna()
        & ind["roll_high"].notna()
        & ind["vol_avg"].notna()
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    roll_low_arr = ind["roll_low"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        stop_level = entry_price - mult_exp * entry_atr if not np.isnan(entry_atr) else -np.inf
        time_limit = min(i + hold_bars, n - 1)

        exit_i = None
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            invalidated = (not np.isnan(roll_low_arr[j])) and close_arr[j] < roll_low_arr[j]
            hard_stop = close_arr[j] < stop_level
            if invalidated or hard_stop:
                exit_i = j
                break
        if exit_i is None:
            exit_i = time_limit
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits