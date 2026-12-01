import pandas as pd
import numpy as np

PARAM_SPACE = {
    "semana_barras": (10, 35, "int"),
    "percentil_cierre": (0.1, 0.35, "float"),
    "compresion_pct": (0.3, 0.8, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, semana_barras, percentil_cierre, compresion_pct, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    roll_max = high.rolling(semana_barras).max()
    roll_min = low.rolling(semana_barras).min()
    roll_mean = close.rolling(semana_barras).mean()

    rng = roll_max - roll_min
    close_pos = (close - roll_min) / rng.replace(0, np.nan)

    rel_range = rng / close.replace(0, np.nan)

    semanas_52_barras = semana_barras * 52
    rel_range_pct_rank = rel_range.rolling(semanas_52_barras, min_periods=semana_barras).apply(
        lambda x: (x.iloc[-1] <= x).mean(), raw=False
    )

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["roll_mean"] = roll_mean
    out["rng"] = rng
    out["close_pos"] = close_pos
    out["rel_range"] = rel_range
    out["rel_range_pct_rank"] = rel_range_pct_rank
    return out


def generate_signals(df, semana_barras, percentil_cierre, compresion_pct, hold_bars):
    ind = indicators(df, semana_barras, percentil_cierre, compresion_pct, hold_bars)

    close = df["close"]
    idx = df.index

    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    # first bar of friday: friday bar whose previous bar is not friday (or start of data)
    prev_is_friday = is_friday.shift(1).fillna(False).astype(bool)
    is_first_friday_bar = is_friday & (~prev_is_friday)

    close_pos = ind["close_pos"]
    rel_range_pct_rank = ind["rel_range_pct_rank"]
    roll_mean = ind["roll_mean"]

    condicion = (
        is_first_friday_bar
        & (close_pos < percentil_cierre)
        & (rel_range_pct_rank < compresion_pct)
    )

    entries = condicion.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries.values)[0]
    mean_at_entry = roll_mean.values

    for pos in entry_positions:
        target_mean = mean_at_entry[pos]
        exit_pos = min(pos + hold_bars, n - 1)
        exited = False
        for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
            if not np.isnan(target_mean) and close.values[j] > target_mean:
                exits.iloc[j] = True
                exited = True
                break
        if not exited:
            exits.iloc[exit_pos] = True

    return entries, exits