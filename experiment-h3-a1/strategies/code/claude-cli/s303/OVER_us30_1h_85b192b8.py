import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rango_pctl": (0.3, 1.3, "float"),
    "n_rango": (5, 60, "int"),
    "n_ma": (5, 50, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _daily_stats(df, n_rango):
    day_keys = df.index.normalize()

    daily_high = df["high"].groupby(day_keys).max()
    daily_low = df["low"].groupby(day_keys).min()
    daily_close = df["close"].groupby(day_keys).last()

    daily_range = daily_high - daily_low

    # mediana del rango diario de los ultimos n_rango dias, SIN incluir el dia
    # en curso (shift(1) mueve la serie hacia adelante -> usa solo pasado)
    median_range_prev = daily_range.shift(1).rolling(n_rango, min_periods=n_rango).median()

    prev_close = daily_close.shift(1)
    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close).abs()
    tr3 = (daily_low - prev_close).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_prev = daily_tr.shift(1).rolling(n_rango, min_periods=n_rango).mean()

    return day_keys, median_range_prev, atr_prev


def indicators(df, rango_pctl, n_rango, n_ma, hold_bars, stop_atr):
    day_keys, median_range_prev, atr_prev = _daily_stats(df, n_rango)

    # rango de la sesion en curso medido solo sobre barras ya completadas
    grp_high = df["high"].groupby(day_keys).cummax()
    grp_low = df["low"].groupby(day_keys).cummin()
    rango_hoy = grp_high - grp_low

    mediana_rango_prev = pd.Series(
        median_range_prev.reindex(day_keys).to_numpy(), index=df.index
    )
    atr_prev_bar = pd.Series(
        atr_prev.reindex(day_keys).to_numpy(), index=df.index
    )

    sma = df["close"].rolling(n_ma, min_periods=n_ma).mean()
    cierre_menos_sma = df["close"] - sma

    ratio_rango = rango_hoy / mediana_rango_prev.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "rango_hoy": rango_hoy,
            "mediana_rango_prev": mediana_rango_prev,
            "ratio_rango": ratio_rango,
            "cierre_menos_sma": cierre_menos_sma,
            "atr_prev": atr_prev_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_pctl, n_rango, n_ma, hold_bars, stop_atr):
    day_keys, median_range_prev, atr_prev = _daily_stats(df, n_rango)

    grp_high = df["high"].groupby(day_keys).cummax()
    grp_low = df["low"].groupby(day_keys).cummin()
    rango_hoy = grp_high - grp_low

    mediana_rango_prev_bar = pd.Series(
        median_range_prev.reindex(day_keys).to_numpy(), index=df.index
    )
    atr_prev_bar = pd.Series(
        atr_prev.reindex(day_keys).to_numpy(), index=df.index
    )

    sma = df["close"].rolling(n_ma, min_periods=n_ma).mean()

    # ultima barra y primera barra de cada sesion, determinadas solo con
    # informacion propia del dia (causal: se conoce en el momento en que
    # esa barra cierra)
    idx_series = df.index.to_series()
    last_ts = idx_series.groupby(day_keys).transform("max")
    first_ts = idx_series.groupby(day_keys).transform("min")
    is_session_end = idx_series == last_ts
    is_session_start = idx_series == first_ts

    condicion_contraccion = rango_hoy < (rango_pctl * mediana_rango_prev_bar)
    condicion_tendencia = df["close"] > sma

    raw_entries = (is_session_end & condicion_contraccion & condicion_tendencia).fillna(False)

    # salida por tiempo: hold_bars barras despues de la reapertura
    # (shift positivo -> solo usa informacion pasada respecto a cada barra)
    exits_time = (
        is_session_start.astype(int)
        .shift(hold_bars - 1, fill_value=0)
        .astype(bool)
    )

    close = df["close"].to_numpy()
    entries_arr = raw_entries.to_numpy()
    exits_time_arr = exits_time.to_numpy()
    atr_arr = atr_prev_bar.to_numpy()

    n = len(df)
    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr_arr[i]
            final_entries[i] = True
            continue

        if in_position:
            stop_hit = False
            if entry_price and not np.isnan(entry_atr) and not np.isnan(entry_price):
                cum_ret = close[i] / entry_price - 1.0
                umbral_stop = -stop_atr * (entry_atr / entry_price)
                if cum_ret < umbral_stop:
                    stop_hit = True

            if stop_hit or exits_time_arr[i]:
                final_exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(final_exits, index=df.index)
    return entries, exits