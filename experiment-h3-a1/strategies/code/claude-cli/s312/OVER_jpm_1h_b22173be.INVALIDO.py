import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (5, 60, "int"),        # dias previos para el rango diario medio
    "exp_mult": (0.5, 2.5, "float"),  # multiplicador de expansion maxima permitida
    "min_pos_frac": (0.0, 0.6, "float"),  # posicion minima del cierre dentro del rango diario
    "hold_bars": (2, 20, "int"),      # limite de barras en la operacion (salida de seguridad)
}


def indicators(df, range_n, exp_mult, min_pos_frac, hold_bars):
    idx = df.index
    dates = pd.Series(idx.normalize() if hasattr(idx, "normalize") else idx.date, index=idx)
    hours = pd.Series(idx.hour, index=idx)

    # Primer bar de la sesion: cambia la fecha respecto de la barra anterior.
    # Es causal: solo compara la barra actual contra la anterior (shift hacia atras).
    is_first_bar = (dates != dates.shift(1))
    is_first_bar.iloc[0] = True

    # Ultimo bar de la sesion regular (cierre ~16:00 ET -> barra horaria que arranca a las 15h).
    # Es una regla de calendario fija de mercado, no informacion futura de precios.
    is_last_bar = (hours == 15)

    # Rango intradia acumulado: solo usa barras ya vistas del dia en curso (causal).
    day_high = df.groupby(dates)["high"].cummax()
    day_low = df.groupby(dates)["low"].cummin()
    day_range = (day_high - day_low)

    # Rango final de cada dia YA CERRADO, para promediar dias PREVIOS (nunca el dia en curso).
    daily_high_final = df.groupby(dates)["high"].max()
    daily_low_final = df.groupby(dates)["low"].min()
    daily_range_final = daily_high_final - daily_low_final
    avg_range_prior_daily = daily_range_final.rolling(range_n, min_periods=range_n).mean().shift(1)
    avg_range_prior = dates.map(avg_range_prior_daily)

    day_range_safe = day_range.replace(0, np.nan)
    pos_in_range = (df["close"] - day_low) / day_range_safe

    out = pd.DataFrame(index=idx)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["day_range"] = day_range
    out["avg_range_prior"] = avg_range_prior
    out["pos_in_range"] = pos_in_range
    out["range_ratio"] = day_range / avg_range_prior.replace(0, np.nan)
    return out


def generate_signals(df, range_n, exp_mult, min_pos_frac, hold_bars):
    ind = indicators(df, range_n, exp_mult, min_pos_frac, hold_bars)

    is_first_bar = ind["is_first_bar"] > 0.5
    is_last_bar = ind["is_last_bar"] > 0.5
    day_range = ind["day_range"]
    avg_range_prior = ind["avg_range_prior"]
    pos_in_range = ind["pos_in_range"]

    valid = day_range.notna() & avg_range_prior.notna() & pos_in_range.notna()
    cond_no_expansion = day_range < (exp_mult * avg_range_prior)
    cond_not_min = pos_in_range >= min_pos_frac

    entries = (is_last_bar & valid & cond_no_expansion & cond_not_min).fillna(False)

    n = len(df)
    pos_arr = np.arange(n)
    entry_positions = np.where(entries.values, pos_arr, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill()
    has_entry = ~np.isnan(last_entry_pos.values)
    bars_since_entry = pos_arr - np.where(has_entry, last_entry_pos.values, np.nan)

    exit_by_open = has_entry & (bars_since_entry >= 1) & is_first_bar.values
    exit_by_hold = has_entry & (bars_since_entry >= hold_bars)

    exits = pd.Series(exit_by_open | exit_by_hold, index=df.index).fillna(False)

    return entries, exits