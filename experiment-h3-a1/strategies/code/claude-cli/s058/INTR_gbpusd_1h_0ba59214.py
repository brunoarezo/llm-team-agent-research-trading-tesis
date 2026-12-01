import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (5, 8, "int"),
    "hora_corte": (9, 12, "int"),
    "umbral_pct": (0.05, 0.6, "float"),
    "hold_bars": (4, 12, "int"),
    "vol_lookback": (10, 40, "int"),
}


def indicators(df, hora_inicio, hora_corte, umbral_pct, hold_bars, vol_lookback):
    idx = df.index
    hours = idx.hour

    # Rango medio reciente de la sesion (proxy de volatilidad intradia),
    # usando solo barras ya cerradas.
    bar_range = (df["high"] - df["low"])
    avg_range = bar_range.rolling(vol_lookback, min_periods=vol_lookback).mean()

    open_win = pd.Series(np.nan, index=idx)
    close_win = pd.Series(np.nan, index=idx)
    low_win = pd.Series(np.nan, index=idx)

    is_open_hour = (hours == hora_inicio)
    is_cut_hour = (hours == hora_corte)

    open_win = df["open"].where(is_open_hour).groupby(idx.normalize()).transform(
        lambda s: s.ffill()
    )
    close_win = df["close"].where(is_cut_hour).groupby(idx.normalize()).transform(
        lambda s: s.ffill()
    )

    in_window = (hours >= hora_inicio) & (hours <= hora_corte)
    low_in_window = df["low"].where(in_window)
    low_win = low_in_window.groupby(idx.normalize()).cummin()

    morning_return = close_win - open_win
    morning_return_pct = morning_return / open_win

    threshold = umbral_pct * (avg_range / df["close"])

    out = pd.DataFrame(index=idx)
    out["open_win"] = open_win
    out["close_win"] = close_win
    out["low_win"] = low_win
    out["avg_range"] = avg_range
    out["morning_return_pct"] = morning_return_pct
    out["threshold"] = threshold
    out["is_cut_hour"] = is_cut_hour
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_inicio, hora_corte, umbral_pct, hold_bars, vol_lookback):
    ind = indicators(df, hora_inicio, hora_corte, umbral_pct, hold_bars, vol_lookback)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cut_positions = np.where(ind["is_cut_hour"].to_numpy())[0]

    valid = (
        ind["morning_return_pct"] > ind["threshold"]
    ) & ind["threshold"].notna() & ind["morning_return_pct"].notna()

    entry_indices = []
    for pos in cut_positions:
        entry_pos = pos + 1
        if entry_pos >= n:
            continue
        if not valid.iloc[pos]:
            continue
        entries.iloc[entry_pos] = True
        entry_indices.append((entry_pos, ind["low_win"].iloc[pos]))

    for entry_pos, stop_level in entry_indices:
        max_hold_pos = min(entry_pos + hold_bars, n - 1)
        exit_pos = max_hold_pos
        for j in range(entry_pos, max_hold_pos + 1):
            if not np.isnan(stop_level) and df["close"].iloc[j] < stop_level:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits