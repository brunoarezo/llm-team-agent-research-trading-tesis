import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_k": (0.2, 2.0, "float"),
    "n_atr": (10, 50, "int"),
    "h_barras": (8, 28, "int"),
    "n_stop": (3, 12, "int"),
    "umbral_pos": (0.5, 0.9, "float"),
}


def _weekly_prev_stats(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    week_period = df.index.to_period("W")
    wp_series = pd.Series(week_period, index=df.index)

    tmp = pd.DataFrame(
        {
            "open": open_,
            "close": close,
            "high": high,
            "low": low,
            "atr": atr,
            "_wp": wp_series,
        }
    )

    weekly = tmp.groupby("_wp").agg(
        week_open=("open", "first"),
        week_close=("close", "last"),
        week_high=("high", "max"),
        week_low=("low", "min"),
        atr_end=("atr", "last"),
    )
    # Desplazamos el resumen semanal una semana: la fila correspondiente a la
    # semana actual queda con los agregados de la semana INMEDIATAMENTE
    # anterior, ya cerrada por completo. No hay información futura involucrada.
    weekly_prev = weekly.shift(1)

    week_open_prev = wp_series.map(weekly_prev["week_open"])
    week_close_prev = wp_series.map(weekly_prev["week_close"])
    week_high_prev = wp_series.map(weekly_prev["week_high"])
    week_low_prev = wp_series.map(weekly_prev["week_low"])
    atr_prev = wp_series.map(weekly_prev["atr_end"])

    is_new_week = wp_series != wp_series.shift(1)
    is_new_week.iloc[0] = False

    return (
        week_open_prev,
        week_close_prev,
        week_high_prev,
        week_low_prev,
        atr_prev,
        is_new_week,
        atr,
    )


def indicators(df, umbral_k, n_atr, h_barras, n_stop, umbral_pos):
    (
        week_open_prev,
        week_close_prev,
        week_high_prev,
        week_low_prev,
        atr_prev,
        is_new_week,
        atr,
    ) = _weekly_prev_stats(df, n_atr)

    r_w = week_close_prev / week_open_prev - 1.0
    rango_semana_prev = week_high_prev - week_low_prev
    pos_cierre = (week_close_prev - week_low_prev) / rango_semana_prev.replace(0, np.nan)
    atr_ratio = atr_prev / week_close_prev
    umbral_dinamico = umbral_k * atr_ratio
    low_min_stop = df["low"].rolling(n_stop, min_periods=n_stop).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["r_w"] = r_w
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["umbral_dinamico"] = umbral_dinamico
    out["pos_cierre_semana_prev"] = pos_cierre
    out["week_close_prev"] = week_close_prev
    out["low_min_stop"] = low_min_stop
    out["is_new_week"] = is_new_week.astype(float)
    return out


def generate_signals(df, umbral_k, n_atr, h_barras, n_stop, umbral_pos):
    ind = indicators(df, umbral_k, n_atr, h_barras, n_stop, umbral_pos)

    r_w = ind["r_w"]
    umbral_dinamico = ind["umbral_dinamico"]
    pos_cierre = ind["pos_cierre_semana_prev"]
    is_new_week = ind["is_new_week"].astype(bool)
    low_min_stop = ind["low_min_stop"]

    cond_momentum = r_w > umbral_dinamico
    cond_cierre_direccional = pos_cierre > umbral_pos

    entries = (is_new_week & cond_momentum & cond_cierre_direccional).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    bars_since_entry = idx_arr - entry_idx.values
    salida_horizonte = pd.Series(bars_since_entry >= h_barras, index=df.index)

    salida_stop = df["close"] < low_min_stop

    salida_fin_semana = is_new_week

    exits = (
        salida_horizonte.fillna(False)
        | salida_stop.fillna(False)
        | salida_fin_semana.fillna(False)
    )

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits