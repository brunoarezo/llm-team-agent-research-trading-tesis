import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_target": (1, 3, "int"),        # 0=lunes ... 4=viernes, centrado en miércoles(2), rango amplio 1-3
    "lookback_bars": (8, 40, "int"),    # barras previas que cubren lunes-martes en 1h
    "weak_pct": (10.0, 50.0, "float"),  # percentil de debilidad acumulada
    "hold_bars": (2, 20, "int"),        # duración de la salida por tiempo
    "dist_lookback": (100, 400, "int"), # ventana para construir la distribución de percentiles
}


def _cum_return(df, lookback_bars):
    # Retorno acumulado de las 'lookback_bars' barras previas, ya cerradas
    # respecto a la barra actual (no incluye la barra actual).
    past_close = df["close"].shift(lookback_bars)
    curr_close_prev = df["close"].shift(1)
    cum_ret = (curr_close_prev - past_close) / past_close
    return cum_ret


def _rolling_percentile_rank(series, window):
    # Percentil (0-100) del valor actual dentro de su propia ventana histórica
    # (incluyendo el valor actual), usando solo datos ya observados.
    def rank_last(x):
        last = x[-1]
        return (np.sum(x <= last) / len(x)) * 100.0

    return series.rolling(window=window, min_periods=window).apply(rank_last, raw=True)


def indicators(df, dow_target, lookback_bars, weak_pct, hold_bars, dist_lookback):
    dow = pd.Series(df.index.dayofweek, index=df.index)

    cum_ret = _cum_return(df, lookback_bars)
    pct_rank = _rolling_percentile_rank(cum_ret, dist_lookback)

    is_target_day = (dow == dow_target)

    # marca la primera barra de la sesión (apertura) para cada día
    day_key = pd.Series(df.index.date, index=df.index)
    is_session_open = day_key != day_key.shift(1)

    out = pd.DataFrame(index=df.index)
    out["day_of_week"] = dow
    out["cum_return_prev"] = cum_ret
    out["pct_rank_prev"] = pct_rank
    out["is_target_day"] = is_target_day.astype(int)
    out["is_session_open"] = is_session_open.astype(int)
    return out


def generate_signals(df, dow_target, lookback_bars, weak_pct, hold_bars, dist_lookback):
    ind = indicators(df, dow_target, lookback_bars, weak_pct, hold_bars, dist_lookback)

    weak_condition = (ind["cum_return_prev"] < 0) | (ind["pct_rank_prev"] <= weak_pct)

    entries = (
        (ind["is_target_day"] == 1)
        & (ind["is_session_open"] == 1)
        & weak_condition
    ).fillna(False)

    entries = entries.astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits