import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_dia": (0.2, 2.5, "float"),
    "vent_dias": (10, 80, "int"),
    "hold_bars": (1, 6, "int"),
    "margen_tp": (0.2, 2.5, "float"),
}


def _session_markers(df):
    """Identifica, sin usar información de días futuros, la primera y la
    última barra de cada sesión (día calendario) dentro del propio df."""
    day_id = pd.Series(df.index.date, index=df.index)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    max_pos_per_day = pos.groupby(day_id).transform("max")
    min_pos_per_day = pos.groupby(day_id).transform("min")
    is_last_bar = pos.values == max_pos_per_day.values
    is_first_bar = pos.values == min_pos_per_day.values
    return pd.Series(is_last_bar, index=df.index), pd.Series(is_first_bar, index=df.index)


def _daily_features(df, vent_dias, margen_tp, is_last_bar):
    """Calcula, usando solo barras ya cerradas, el retorno diario hasta el
    cierre de la última barra, su desviación típica móvil, la posición del
    cierre dentro del rango de esa última barra, el rango medio de barra y
    el precio objetivo de TP. Todo queda en las filas de última barra y se
    propaga hacia adelante (ffill, causal) para quedar disponible en la
    primera barra del día hábil siguiente."""
    day_idx = df.index[is_last_bar.values]

    day_close = df.loc[day_idx, "close"]
    day_high = df.loc[day_idx, "high"]
    day_low = df.loc[day_idx, "low"]

    day_return = day_close.pct_change()
    day_return_std = day_return.rolling(vent_dias, min_periods=vent_dias).std()

    day_range = (day_high - day_low).replace(0, np.nan)
    bar_position = (day_close - day_low) / day_range

    avg_bar_range_full = (df["high"] - df["low"]).rolling(
        vent_dias * 7, min_periods=vent_dias * 7
    ).mean()
    avg_bar_range_at_day = avg_bar_range_full.loc[day_idx]

    target_price_day = day_close + margen_tp * avg_bar_range_at_day

    day_return_full = day_return.reindex(df.index).ffill()
    day_return_std_full = day_return_std.reindex(df.index).ffill()
    bar_position_full = bar_position.reindex(df.index).ffill()
    target_price_full = target_price_day.reindex(df.index).ffill()

    return day_return_full, day_return_std_full, bar_position_full, avg_bar_range_full, target_price_full


def indicators(df, umbral_dia, vent_dias, hold_bars, margen_tp):
    is_last_bar, is_first_bar = _session_markers(df)

    day_return_full, day_return_std_full, bar_position_full, avg_bar_range_full, target_price_full = (
        _daily_features(df, vent_dias, margen_tp, is_last_bar)
    )

    threshold_full = -umbral_dia * day_return_std_full

    out = pd.DataFrame(index=df.index)
    out["is_last_bar_of_day"] = is_last_bar.astype(float)
    out["is_first_bar_of_day"] = is_first_bar.astype(float)
    out["daily_return"] = day_return_full
    out["daily_return_std"] = day_return_std_full
    out["daily_return_threshold"] = threshold_full
    out["bar_position_in_range"] = bar_position_full
    out["avg_bar_range"] = avg_bar_range_full
    out["target_price"] = target_price_full
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, umbral_dia, vent_dias, hold_bars, margen_tp):
    is_last_bar, is_first_bar = _session_markers(df)

    ind = indicators(df, umbral_dia, vent_dias, hold_bars, margen_tp)

    weak_day = (
        (ind["daily_return"] < ind["daily_return_threshold"])
        & (ind["bar_position_in_range"] < 0.33)
    )

    # Entrada: primera barra de la jornada siguiente a un día débil,
    # ejecutada en su apertura (no dentro del hueco no operable).
    entries = (is_first_bar & weak_day).fillna(False)
    entries = entries.astype(bool)

    # Salida (a): transcurren hold_bars barras de 1h desde la entrada.
    exit_hold = entries.shift(hold_bars, fill_value=False).astype(bool)

    # Salida (b): el precio supera el objetivo de TP vigente.
    exit_tp = (df["close"] > ind["target_price"]).fillna(False)

    # Salida (c): cierre de la sesión regular del día de entrada (no se
    # mantiene una segunda noche).
    exit_session_close = is_last_bar

    exits = (exit_hold | exit_tp | exit_session_close).fillna(False)
    exits = exits.astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits