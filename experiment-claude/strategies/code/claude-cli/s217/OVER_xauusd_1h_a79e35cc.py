import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (18, 22, "int"),
    "hold_bars": (8, 16, "int"),
    "comp_n": (3, 12, "int"),
    "comp_mult": (0.5, 1.5, "float"),
}


def indicators(df, entry_hour, hold_bars, comp_n, comp_mult):
    rng = df["high"] - df["low"]
    roll_range = rng.rolling(comp_n).max() - (df["low"].rolling(comp_n).min() * 0) 
    # rango de las ultimas comp_n barras: max(high) - min(low) sobre esa ventana
    roll_high = df["high"].rolling(comp_n).max()
    roll_low = df["low"].rolling(comp_n).min()
    compression_range = roll_high - roll_low

    median_range_100 = compression_range.rolling(100).median()

    is_hour = pd.Series(df.index.hour == entry_hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["compression_range"] = compression_range
    out["median_range_100"] = median_range_100
    out["threshold"] = median_range_100 * comp_mult
    out["is_entry_hour"] = is_hour.astype(int)
    out["compressed"] = (compression_range < out["threshold"]).astype(int)
    return out


def generate_signals(df, entry_hour, hold_bars, comp_n, comp_mult):
    ind = indicators(df, entry_hour, hold_bars, comp_n, comp_mult)

    valid = ind["compression_range"].notna() & ind["median_range_100"].notna()
    is_entry_hour = df.index.hour == entry_hour

    entries = (
        pd.Series(is_entry_hour, index=df.index)
        & (ind["compression_range"] < ind["threshold"])
        & valid
    )
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits