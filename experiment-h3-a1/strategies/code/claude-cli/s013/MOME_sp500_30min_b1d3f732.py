import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (17, 23, "int"),          # hora (servidor) de la barra de referencia, ~20 -> barra 20:30
    "close_hour": (19, 23, "int"),           # hora (servidor) de la barra que contiene el cierre oficial
    "upper_third_frac": (0.5, 0.85, "float"),  # umbral de posición dentro del rango de sesión (2/3 ~ 0.667)
    "range_mult": (0.5, 1.5, "float"),       # múltiplo exigido sobre la mediana de rango de sesiones previas
    "lookback_sessions": (10, 30, "int"),    # nº de sesiones cerradas usadas para la mediana de rango
}


def _session_stats(df):
    """Estadísticos intra-sesión calculados de forma causal (solo con datos hasta la barra actual)."""
    session_date = df.index.floor("D")

    session_open = df.groupby(session_date)["open"].transform("first")
    session_high_so_far = df.groupby(session_date)["high"].cummax()
    session_low_so_far = df.groupby(session_date)["low"].cummin()
    session_range_so_far = session_high_so_far - session_low_so_far

    session_return_so_far = (df["close"] - session_open) / session_open

    denom = session_range_so_far.replace(0.0, np.nan)
    position_in_range = (df["close"] - session_low_so_far) / denom

    return (
        session_date,
        session_open,
        session_high_so_far,
        session_low_so_far,
        session_range_so_far,
        session_return_so_far,
        position_in_range,
    )


def indicators(df, entry_hour, close_hour, upper_third_frac, range_mult, lookback_sessions):
    (
        session_date,
        session_open,
        session_high_so_far,
        session_low_so_far,
        session_range_so_far,
        session_return_so_far,
        position_in_range,
    ) = _session_stats(df)

    ref_mask = pd.Series(
        (df.index.hour == entry_hour) & (df.index.minute == 30), index=df.index
    )

    # Valor de "rango de sesión hasta la barra de referencia" para cada sesión (una barra por día).
    ref_range_vals = session_range_so_far.where(ref_mask)
    ref_by_day = ref_range_vals.groupby(session_date).max()
    ref_by_day = ref_by_day.sort_index()

    # Mediana de las últimas N sesiones CERRADAS (excluye la sesión en curso vía shift(1)).
    median_prior_by_day = (
        ref_by_day.rolling(window=lookback_sessions, min_periods=lookback_sessions)
        .median()
        .shift(1)
    )

    session_range_median_prior = pd.Series(
        median_prior_by_day.reindex(session_date).to_numpy(), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["session_return_so_far"] = session_return_so_far
    out["position_in_range"] = position_in_range
    out["session_range_so_far"] = session_range_so_far
    out["session_range_median_prior"] = session_range_median_prior
    return out


def generate_signals(df, entry_hour, close_hour, upper_third_frac, range_mult, lookback_sessions):
    ind = indicators(df, entry_hour, close_hour, upper_third_frac, range_mult, lookback_sessions)

    ref_mask = pd.Series(
        (df.index.hour == entry_hour) & (df.index.minute == 30), index=df.index
    )

    cond_return = ind["session_return_so_far"] > 0
    cond_position = ind["position_in_range"] >= upper_third_frac
    cond_range = (
        ind["session_range_median_prior"].notna()
        & (ind["session_range_so_far"] > (range_mult * ind["session_range_median_prior"]))
    )

    entries = (
        ref_mask
        & cond_return.fillna(False)
        & cond_position.fillna(False)
        & cond_range.fillna(False)
    )

    exits = pd.Series(
        (df.index.hour == close_hour) & (df.index.minute == 0), index=df.index
    )

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits