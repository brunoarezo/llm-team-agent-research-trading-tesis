import pandas as pd
import numpy as np

PARAM_SPACE = {
    "last_hour_utc": (12, 23, "int"),
    "atr_period": (5, 30, "int"),
    "atr_percentile_window": (100, 400, "int"),
    "atr_percentile_threshold": (60.0, 95.0, "float"),
    "stop_pct": (1.0, 5.0, "float"),
}


def indicators(df, last_hour_utc, atr_period, atr_percentile_window,
                atr_percentile_threshold, stop_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # --- True range / ATR, estrictamente causal (solo pasado + barra actual) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Percentil histórico del ATR: rolling quantile, la ventana termina en la
    # barra actual, nunca mira hacia adelante.
    atr_pctile_threshold = atr.rolling(
        window=atr_percentile_window, min_periods=atr_percentile_window
    ).quantile(atr_percentile_threshold / 100.0)

    # --- Apertura del viernes, calculada solo con la primera barra del día ---
    # groupby().transform('first') usa el primer registro CRONOLÓGICO del
    # grupo, que siempre ocurrió antes (o es) la barra actual: no requiere
    # conocer barras futuras del mismo día (a diferencia de 'max'/'size',
    # que sí necesitarían ver el resto del día para saberse completos).
    day_key = df.index.normalize()
    day_open = df.groupby(day_key)["open"].transform("first")

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    cum_return_friday = (close - day_open) / day_open
    cum_return_friday = cum_return_friday.where(is_friday)

    # --- Hora de entrada: comparación directa contra la hora del reloj de la
    # propia barra (dato ya disponible en esa barra), no contra un máximo/
    # tamaño de grupo que dependería de barras futuras del mismo día. ---
    hour_of_day = pd.Series(df.index.hour, index=df.index)
    is_entry_hour = is_friday & (hour_of_day == last_hour_utc)

    # --- Detección de reapertura tras el hueco de fin de semana ---
    # diff() compara cada timestamp solo con el ANTERIOR (backward-looking).
    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    time_diff_hours = time_diff_hours.fillna(0.0)
    is_reopen = time_diff_hours > 20.0  # hueco >20h = fin de semana/festivo

    reopen_id = is_reopen.cumsum()
    # cumcount() solo cuenta cuántas veces se ha visto este id HASTA la
    # barra actual (inclusive): posición 0 = barra de reapertura,
    # posición 1 = segunda barra horaria de la reapertura.
    bar_pos_in_reopen = reopen_id.groupby(reopen_id).cumcount()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pctile_threshold": atr_pctile_threshold,
            "cum_return_friday": cum_return_friday,
            "is_friday": is_friday,
            "is_entry_hour": is_entry_hour,
            "time_diff_hours": time_diff_hours,
            "is_reopen": is_reopen,
            "bar_pos_in_reopen": bar_pos_in_reopen,
        },
        index=df.index,
    )
    return out


def generate_signals(df, last_hour_utc, atr_period, atr_percentile_window,
                       atr_percentile_threshold, stop_pct):
    ind = indicators(
        df, last_hour_utc, atr_period, atr_percentile_window,
        atr_percentile_threshold, stop_pct,
    )

    calm_week = ind["atr"] < ind["atr_pctile_threshold"]
    entries_raw = (
        ind["is_entry_hour"]
        & (ind["cum_return_friday"] < 0)
        & calm_week
    ).fillna(False).to_numpy()

    exit_normal_raw = (ind["bar_pos_in_reopen"] == 1).to_numpy()
    is_reopen = ind["is_reopen"].to_numpy()
    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan

    for i in range(n):
        if in_position:
            # Stop duro evaluado en la propia reapertura (gap de apertura),
            # nunca con información posterior a esa barra.
            if is_reopen[i] and open_arr[i] <= stop_level:
                exits[i] = True
                in_position = False
            elif exit_normal_raw[i]:
                exits[i] = True
                in_position = False

        if (not in_position) and entries_raw[i]:
            entries[i] = True
            in_position = True
            entry_price = close_arr[i]
            stop_level = entry_price * (1.0 - stop_pct / 100.0)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s