import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ref": (10, 60, "int"),
    "hold_bars": (3, 30, "int"),
    "upper_third": (0.55, 0.85, "float"),
}


def indicators(df, n_ref, hold_bars, upper_third):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Mínimo y máximo de referencia calculados con las n_ref barras PREVIAS
    # (excluyendo la barra actual) -> shift(1) antes del rolling.
    min_ref = low.shift(1).rolling(window=n_ref, min_periods=n_ref).min()
    max_ref = high.shift(1).rolling(window=n_ref, min_periods=n_ref).max()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range  # posición del cierre dentro del rango de la barra

    swept = (low < min_ref).astype(float)
    reclaimed = (close > min_ref).astype(float)
    upper_zone = (close_pos >= upper_third).astype(float)

    out = pd.DataFrame(index=df.index)
    out["min_ref"] = min_ref
    out["max_ref"] = max_ref
    out["close_pos"] = close_pos
    out["swept"] = swept
    out["reclaimed"] = reclaimed
    out["upper_zone"] = upper_zone
    return out


def generate_signals(df, n_ref, hold_bars, upper_third):
    ind = indicators(df, n_ref, hold_bars, upper_third)

    min_ref = ind["min_ref"]
    max_ref = ind["max_ref"]
    close_pos = ind["close_pos"]
    low = df["low"]
    close = df["close"]

    valid = min_ref.notna() & max_ref.notna() & close_pos.notna()

    entry_cond = (
        valid
        & (low < min_ref)
        & (close > min_ref)
        & (close_pos >= upper_third)
    )

    entries = entry_cond.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    max_ref_at_entry = max_ref.to_numpy()

    for i in entry_idx:
        target = max_ref_at_entry[i]
        if np.isnan(target):
            continue
        deadline = min(i + hold_bars, n - 1)
        exit_pos = None
        for j in range(i + 1, deadline + 1):
            if close_vals[j] > target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = deadline
        exits.iloc[exit_pos] = True

    return entries, exits