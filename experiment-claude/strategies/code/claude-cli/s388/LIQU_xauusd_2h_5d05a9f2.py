import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "reabs": (0.3, 0.7, "float"),
    "hold_bars": (3, 20, "int"),
}


def _session_mask(idx):
    # dow: 0=lunes ... 4=viernes. Ventana americana de liquidación del viernes
    # (y jueves tarde) en horario UTC aproximado: 17:00-22:00 jueves/viernes.
    dow = idx.dayofweek
    hour = idx.hour
    is_fri = (dow == 4) & (hour >= 12) & (hour <= 23)
    is_thu_late = (dow == 3) & (hour >= 17) & (hour <= 23)
    return is_fri | is_thu_late


def indicators(df, n, k, reabs, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    lower_band = sma - k * std

    bar_range = (high - low).replace(0, np.nan)
    reabsorption = (close - low) / bar_range
    reabsorption = reabsorption.fillna(0.0)

    in_window = pd.Series(_session_mask(df.index), index=df.index)

    extension = low < lower_band

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["reabsorption"] = reabsorption
    out["in_window"] = in_window.astype(float)
    out["extension"] = extension.astype(float)

    return out


def generate_signals(df, n, k, reabs, hold_bars):
    ind = indicators(df, n, k, reabs, hold_bars)

    close = df["close"]
    sma = ind["sma"]

    cond_window = ind["in_window"] > 0.5
    cond_extension = ind["extension"] > 0.5
    cond_reabs = ind["reabsorption"] >= reabs

    valid = sma.notna() & ind["lower_band"].notna()

    entries = cond_window & cond_extension & cond_reabs & valid
    entries = entries.fillna(False)

    n_bars = len(df)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_vals = sma.values

    for i in entry_idx:
        target = min(i + hold_bars, n_bars - 1)
        exit_pos = None
        for j in range(i + 1, target + 1):
            if not np.isnan(sma_vals[j]) and close_vals[j] >= sma_vals[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = target
        exits.iloc[exit_pos] = True

    return entries, exits