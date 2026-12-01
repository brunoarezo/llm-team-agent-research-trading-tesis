import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_gap": (0.2, 1.5, "float"),
    "n_vol": (10, 60, "int"),
    "frac_rec": (0.3, 0.9, "float"),
    "hold_bars": (2, 12, "int"),
    "stop_mult": (0.5, 3.0, "float"),
}


def indicators(df, umbral_gap, n_vol, frac_rec, hold_bars, stop_mult):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    # sesion europea = dia natural de la barra (el gdaxi no cotiza de noche,
    # asi que la primera barra de cada dia natural es la reapertura de Fráncfort)
    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar = dates != dates.shift(1)
    is_first_bar.iloc[0] = True

    prev_close = close.shift(1)  # cierre de la ultima barra de la sesion anterior

    # volatilidad horaria estimada SOLO con informacion previa a la barra actual
    log_ret = np.log(close) - np.log(close.shift(1))
    vol = log_ret.rolling(n_vol, min_periods=n_vol).std().shift(1)

    # hueco de apertura normalizado
    gap = np.log(open_) - np.log(prev_close)
    gap_z = gap / vol.replace(0, np.nan)

    # minimo de las n_vol barras previas (excluye la barra actual) -> filtro estructural
    rolling_min_low = low.rolling(n_vol, min_periods=n_vol).min().shift(1)

    gap_first = gap.where(is_first_bar)
    gap_z_first = gap_z.where(is_first_bar)

    # nivel de recuperacion objetivo y nivel de stop, definidos solo en la
    # propia barra de apertura de sesion (dependen unicamente de esa barra)
    gap_abs_price = (prev_close - open_).where(is_first_bar)
    target_level = (prev_close - (1.0 - frac_rec) * gap_abs_price.abs()).where(is_first_bar)
    stop_level_log = (np.log(low) - stop_mult * vol).where(is_first_bar)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap_first
    out["gap_z"] = gap_z_first
    out["vol"] = vol
    out["rolling_min_low"] = rolling_min_low
    out["target_level"] = target_level
    out["stop_level_log"] = stop_level_log
    out["is_first_bar"] = is_first_bar.astype(float)
    return out


def generate_signals(df, umbral_gap, n_vol, frac_rec, hold_bars, stop_mult):
    ind = indicators(df, umbral_gap, n_vol, frac_rec, hold_bars, stop_mult)

    close = df["close"]

    is_first_bar = ind["is_first_bar"].values == 1.0
    gap_z_vals = ind["gap_z"].values
    min_low_vals = ind["rolling_min_low"].values
    target_vals = ind["target_level"].values
    stop_vals = ind["stop_level_log"].values
    close_vals = close.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    trade_target = np.nan
    trade_stop_log = np.nan

    for i in range(n):
        if not in_position:
            if (
                is_first_bar[i]
                and not np.isnan(gap_z_vals[i])
                and gap_z_vals[i] < -umbral_gap
                and not np.isnan(min_low_vals[i])
                and close_vals[i] >= min_low_vals[i]
            ):
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
                trade_target = target_vals[i]
                trade_stop_log = stop_vals[i]
        else:
            bars_since_entry += 1

            hit_target = (not np.isnan(trade_target)) and close_vals[i] > trade_target
            hit_time = bars_since_entry >= hold_bars
            hit_stop = (
                not np.isnan(trade_stop_log)
                and close_vals[i] > 0
                and math.log(close_vals[i]) < trade_stop_log
            )

            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                trade_target = np.nan
                trade_stop_log = np.nan

    return entries, exits