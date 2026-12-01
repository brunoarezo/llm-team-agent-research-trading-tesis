import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.3, 2.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (1, 4, "int"),
    "max_bar_mult": (1.2, 3.0, "float"),
    "stop_atr_mult": (0.5, 2.0, "float"),
}


def _build_components(df, k, n_atr, max_bar_mult):
    dates = df.index.normalize()

    bar_range = df["high"] - df["low"]

    # Agregados diarios causales (solo usan el rango diario completo de días
    # YA CERRADOS, nunca el día en curso).
    daily = df.groupby(dates).agg(day_high=("high", "max"), day_low=("low", "min"))
    daily["day_range"] = daily["day_high"] - daily["day_low"]
    daily["atr_d"] = (
        daily["day_range"].rolling(n_atr, min_periods=n_atr).mean().shift(1)
    )

    day_labels = dates.to_series(index=df.index)
    atr_d = day_labels.map(daily["atr_d"])

    day_open = df.groupby(dates)["open"].transform("first")

    # Última barra de la sesión: se determina por estructura de calendario
    # (hora de cierre del mercado), no por información de precio futura.
    grp = df.groupby(dates)
    cumcount_from_end = grp.cumcount(ascending=False)
    is_last_bar = (cumcount_from_end == 0).astype(bool)

    # Máximo rango de barra del día ANTES de la barra actual (causal: shift
    # hacia atrás + cummax dentro del día).
    shifted_range = bar_range.groupby(dates).shift(1)
    prior_max_bar_range = shifted_range.groupby(dates).cummax()
    prior_max_bar_range = prior_max_bar_range.fillna(np.inf)

    r_last = (df["close"] - df["open"]) / df["open"]
    cum_return_before_last = (df["open"] - day_open) / day_open

    cond_a = r_last < (-k * atr_d / df["close"])
    cond_b = cum_return_before_last > (-2.0 * k * atr_d / df["close"])
    cond_c = bar_range <= (max_bar_mult * prior_max_bar_range)

    return {
        "atr_d": atr_d,
        "bar_range": bar_range,
        "prior_max_bar_range": prior_max_bar_range,
        "r_last": r_last,
        "cum_return_before_last": cum_return_before_last,
        "is_last_bar": is_last_bar,
        "cond_a": cond_a,
        "cond_b": cond_b,
        "cond_c": cond_c,
    }


def indicators(df, k, n_atr, hold_bars, max_bar_mult, stop_atr_mult):
    c = _build_components(df, k, n_atr, max_bar_mult)
    out = pd.DataFrame(index=df.index)
    out["atr_d"] = c["atr_d"]
    out["bar_range"] = c["bar_range"]
    out["prior_max_bar_range"] = c["prior_max_bar_range"]
    out["r_last"] = c["r_last"]
    out["cum_return_before_last"] = c["cum_return_before_last"]
    out["is_last_bar"] = c["is_last_bar"].astype(float)
    out["cond_a"] = c["cond_a"].astype(float)
    out["cond_b"] = c["cond_b"].astype(float)
    out["cond_c"] = c["cond_c"].astype(float)
    return out


def generate_signals(df, k, n_atr, hold_bars, max_bar_mult, stop_atr_mult):
    c = _build_components(df, k, n_atr, max_bar_mult)

    atr_d = c["atr_d"]
    is_last_bar = c["is_last_bar"]
    cond_a = c["cond_a"]
    cond_b = c["cond_b"]
    cond_c = c["cond_c"]

    entries_raw = (
        is_last_bar
        & cond_a.fillna(False)
        & cond_b.fillna(False)
        & cond_c.fillna(False)
        & atr_d.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    atr_values = atr_d.values
    raw_values = entries_raw.values
    n = len(df)

    in_position = False
    entry_idx = -1
    exit_target_idx = -1
    stop_level = -np.inf

    for i in range(n):
        if not in_position:
            if raw_values[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                stop_level = low[i] - stop_atr_mult * atr_values[i]
                exit_target_idx = i + hold_bars
        else:
            if i > entry_idx:
                if low[i] < stop_level:
                    exits.iloc[i] = True
                    in_position = False
                    continue
                if i >= exit_target_idx:
                    exits.iloc[i] = True
                    in_position = False

    if in_position and n > 0:
        exits.iloc[-1] = True

    return entries, exits