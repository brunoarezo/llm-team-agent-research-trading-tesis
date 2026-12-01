import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_weeks": (8, 52, "int"),
    "g_mult": (0.5, 3.0, "float"),
    "absorption_frac": (0.3, 0.8, "float"),
    "h_bars": (2, 8, "int"),
}


def _weekly_structure(df):
    """Bloques causales comunes: identificador de semana ISO, marca de
    primera barra de la semana, hueco de apertura y desviación típica
    de huecos pasados. No usa ninguna barra futura respecto a la fila
    en la que se calcula cada valor."""
    iso = df.index.isocalendar()
    week_id = pd.Series(
        iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), index=df.index
    )

    is_new_week = week_id.ne(week_id.shift(1))
    if len(is_new_week) > 0:
        is_new_week.iloc[0] = False  # la primera barra del dataset no tiene semana previa

    prev_close = df["close"].shift(1)
    gap = df["open"] - prev_close

    return week_id, is_new_week, prev_close, gap


def indicators(df, n_weeks, g_mult, absorption_frac, h_bars):
    week_id, is_new_week, prev_close, gap = _weekly_structure(df)

    # Serie de huecos solo en las barras de apertura de semana, con la
    # desviación típica calculada con las n_weeks semanas ANTERIORES
    # (shift(1) sobre la serie ya reducida a nivel semanal excluye el
    # hueco de la semana actual, evitando cualquier fuga de información).
    weekly_gap = gap[is_new_week]
    weekly_gap_std = weekly_gap.rolling(window=n_weeks, min_periods=n_weeks).std().shift(1)

    gap_std = pd.Series(np.nan, index=df.index)
    gap_std.loc[weekly_gap_std.index] = weekly_gap_std.to_numpy()

    gap_std_safe = gap_std.replace(0, np.nan)
    gap_zscore = gap / gap_std_safe

    rng = df["high"] - df["low"]
    absorption_ratio = pd.Series(
        np.where(rng > 0, (df["close"] - df["low"]) / rng, np.nan), index=df.index
    )

    bars_since_entry = df.groupby(week_id).cumcount()

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id
    out["is_new_week"] = is_new_week.astype(int)
    out["gap"] = gap
    out["gap_std"] = gap_std
    out["gap_zscore"] = gap_zscore
    out["absorption_ratio"] = absorption_ratio
    out["bars_in_week"] = bars_since_entry
    out["gap_threshold"] = g_mult * gap_std
    out["absorption_threshold"] = absorption_frac
    out["h_bars_param"] = h_bars
    return out


def generate_signals(df, n_weeks, g_mult, absorption_frac, h_bars):
    week_id, is_new_week, prev_close, gap = _weekly_structure(df)
    ind = indicators(df, n_weeks, g_mult, absorption_frac, h_bars)

    gap_std = ind["gap_std"]
    absorption_ratio = ind["absorption_ratio"]

    # --- Entradas ---
    # Hueco bajista, de magnitud mayor a g_mult desviaciones típicas de los
    # huecos de las n_weeks semanas previas, con absorción (cierre por
    # encima de la mitad -o la fracción elegida- del rango de la barra).
    entries = (
        is_new_week
        & (gap < 0)
        & (gap.abs() > (g_mult * gap_std))
        & (absorption_ratio > absorption_frac)
    ).fillna(False)

    # --- Nivel de referencia por operación (broadcast causal dentro de cada semana) ---
    entry_low = df["low"].where(entries).groupby(week_id).transform("first")
    entry_week_prev_close = prev_close.where(entries).groupby(week_id).transform("first")
    has_open_trade_week = entry_low.notna()

    bars_since_entry = df.groupby(week_id).cumcount()

    # --- Salidas ---
    # 1) Límite temporal: cerrar al cierre de la barra h de la sesión (h_bars
    #    cuenta la barra de entrada como barra 1).
    exit_time = bars_since_entry >= (h_bars - 1)
    # 2) Hueco cerrado: el precio recupera el cierre de la semana anterior.
    exit_gap_closed = df["close"] >= entry_week_prev_close
    # 3) Stop por debajo del mínimo de la barra de entrada.
    exit_stop = df["low"] < entry_low

    exits = (has_open_trade_week & (exit_time | exit_gap_closed | exit_stop)).fillna(False)

    return entries, exits