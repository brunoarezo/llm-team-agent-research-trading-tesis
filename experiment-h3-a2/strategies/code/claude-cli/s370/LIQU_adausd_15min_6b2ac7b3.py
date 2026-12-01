import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 10, "int"),
    "ancho_horas": (2, 8, "int"),
    "n_act": (10, 60, "int"),
    "q": (10.0, 40.0, "float"),
    "hold_bars": (20, 150, "int"),
}


def indicators(df, hora_ini, ancho_horas, n_act, q, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes, 6=domingo
    hour = idx.hour

    is_sunday = pd.Series(dow == 6, index=idx)
    hora_fin = (hora_ini + ancho_horas) % 24
    if hora_ini < hora_fin:
        in_window = pd.Series((hour >= hora_ini) & (hour < hora_fin), index=idx)
    else:
        in_window = pd.Series((hour >= hora_ini) | (hour < hora_fin), index=idx)

    vol_roll_n = df["volume"].rolling(n_act, min_periods=n_act).mean()
    vol_roll_n_prev = vol_roll_n.shift(1)

    vol_pctile = vol_roll_n_prev.rolling(200, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    close_mean_n = df["close"].rolling(n_act, min_periods=n_act).mean().shift(1)
    high_max_n = df["high"].rolling(n_act, min_periods=n_act).max().shift(1)

    out = pd.DataFrame(index=idx)
    out["is_sunday"] = is_sunday
    out["in_window"] = in_window
    out["vol_roll_n_prev"] = vol_roll_n_prev
    out["vol_pctile"] = vol_pctile
    out["close_mean_n_prev"] = close_mean_n
    out["high_max_n_prev"] = high_max_n
    out["q_threshold"] = q
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_ini, ancho_horas, n_act, q, hold_bars):
    ind = indicators(df, hora_ini, ancho_horas, n_act, q, hold_bars)

    deprimido = ind["vol_pctile"] <= q
    barato = df["close"] < ind["close_mean_n_prev"]

    entries = (
        ind["is_sunday"]
        & ind["in_window"]
        & deprimido
        & barato
        & ind["vol_pctile"].notna()
        & ind["close_mean_n_prev"].notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    high_max_vals = ind["high_max_n_prev"].to_numpy()
    close_vals = df["close"].to_numpy()

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        early_exit_pos = None
        ref_high = high_max_vals[pos]
        if not np.isnan(ref_high):
            limit = min(time_exit_pos, n - 1)
            for j in range(pos + 1, limit + 1):
                if close_vals[j] > ref_high:
                    early_exit_pos = j
                    break
        exit_pos = early_exit_pos if early_exit_pos is not None else time_exit_pos
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits