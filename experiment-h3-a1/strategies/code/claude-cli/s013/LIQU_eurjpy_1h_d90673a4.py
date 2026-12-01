import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_low": (0.05, 0.45, "float"),
    "n_days": (5, 60, "int"),
    "k_stop": (0.1, 1.0, "float"),
    "recovery_frac": (0.2, 0.8, "float"),
}


def indicators(df, pos_low, n_days, k_stop, recovery_frac):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    # Ventana asiática cerrada: barras 00:00 ... 07:00 (8 barras horarias)
    asian_mask = hours <= 7

    asia = df.loc[asian_mask, ["open", "high", "low", "close"]].copy()
    asia["date"] = dates[asian_mask]
    grouped = asia.groupby("date")

    open_asia = grouped["open"].first()
    close_asia = grouped["close"].last()
    min_low = grouped["low"].min()
    max_high = grouped["high"].max()
    R = max_high - min_low
    R_safe = R.replace(0, np.nan)
    pos = (close_asia - min_low) / R_safe
    asian_return = close_asia / open_asia - 1.0

    daily = pd.DataFrame({
        "open_asia": open_asia,
        "close_asia": close_asia,
        "min_low": min_low,
        "max_high": max_high,
        "R": R,
        "pos": pos,
        "asian_return": asian_return,
    })

    # mediana del rango asiático de los n_days días previos (excluye el día actual)
    daily["median_R_prev"] = (
        daily["R"].shift(1).rolling(window=n_days, min_periods=n_days).median()
    )

    daily["midpoint"] = daily["min_low"] + recovery_frac * daily["R"]
    daily["stop_level"] = daily["min_low"] - k_stop * daily["R"]

    # Proyectar los valores diarios sobre las barras del propio día
    daily_full = daily.reindex(dates)
    daily_full.index = idx

    # Solo son "conocidos" a partir de que la ventana asiática cerró (hora >= 08:00)
    known = hours >= 8
    out_cols = ["R", "pos", "asian_return", "median_R_prev", "midpoint", "stop_level"]
    out = daily_full[out_cols].copy()
    out.loc[~known, :] = np.nan

    return out


def generate_signals(df, pos_low, n_days, k_stop, recovery_frac):
    ind = indicators(df, pos_low, n_days, k_stop, recovery_frac)
    idx = df.index
    hours = idx.hour

    # --- Entrada: solo en la primera barra de la ventana europea (08:00) ---
    entry_hour = hours == 8
    cond_pos = ind["pos"] < pos_low
    cond_range = ind["R"] > ind["median_R_prev"]
    cond_ret = ind["asian_return"] < 0

    entries = (entry_hour & cond_pos & cond_range & cond_ret).fillna(False)

    # --- Salida: recuperación de punto medio, stop, o cierre de la barra 16:00 ---
    in_recovery_window = (hours >= 8) & (hours <= 16)
    recovery_hit = ((df["high"] >= ind["midpoint"]) & in_recovery_window).fillna(False)
    stop_hit = ((df["low"] <= ind["stop_level"]) & in_recovery_window).fillna(False)
    time_exit = hours == 16

    exits = recovery_hit | stop_hit | time_exit

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits