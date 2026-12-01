import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.1, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, umbral_cierre, hold_bars, stop_atr, atr_period):
    date = _session_date(df)

    # Rango intradía acumulado SOLO con barras ya cerradas del día (causal).
    day_high_so_far = df.groupby(date)["high"].cummax()
    day_low_so_far = df.groupby(date)["low"].cummin()
    day_range_so_far = day_high_so_far - day_low_so_far

    # Primera barra del día: compara con la fecha de la barra ANTERIOR (pasado),
    # nunca con la siguiente -> no usa información futura.
    is_first_bar_of_day = (date != date.shift(1)).fillna(True)

    # Cierre diario: se toma el último close de CADA día ya transcurrido y se
    # desplaza un día hacia adelante (shift(1) sobre la serie DIARIA, no sobre
    # la serie intradía). Así, el valor asignado a un día solo usa información
    # de días anteriores ya cerrados, nunca del día en curso ni de barras
    # futuras dentro del mismo día.
    daily_close = df.groupby(date)["close"].last()
    prev_day_close_daily = daily_close.shift(1)
    prev_day_close = date.map(prev_day_close_daily)

    # Retorno del día calculado con el close DE LA PROPIA BARRA (no con el
    # último close del día, que todavía no se conoce en barras intradía
    # anteriores a la última). Esto elimina el uso de datos futuros.
    day_return = df["close"] / prev_day_close - 1.0

    # Umbral de cierre débil respecto al rango acumulado hasta la barra actual.
    close_threshold = day_low_so_far + umbral_cierre * day_range_so_far

    # ATR(atr_period) causal estándar (usa shift(1) del close, es decir pasado).
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(
        {
            "day_high_so_far": day_high_so_far,
            "day_low_so_far": day_low_so_far,
            "day_range_so_far": day_range_so_far,
            "close_threshold": close_threshold,
            "prev_day_close": prev_day_close,
            "day_return": day_return,
            "atr": atr,
            "is_first_bar_of_day": is_first_bar_of_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_cierre, hold_bars, stop_atr, atr_period):
    ind = indicators(df, umbral_cierre, hold_bars, stop_atr, atr_period)

    close = df["close"].to_numpy()
    close_threshold = ind["close_threshold"].to_numpy()
    day_return = ind["day_return"].to_numpy()
    atr = ind["atr"].to_numpy()
    is_first_bar_of_day = ind["is_first_bar_of_day"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Señal de cierre débil candidato (condición (1) y (2) del enunciado).
    weak_close = (close < close_threshold) & (day_return < 0)
    valid = ~np.isnan(close_threshold) & ~np.isnan(day_return)
    candidate_entry = weak_close & valid

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_idx = -1
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            do_exit = False

            # Salida en la primera barra de la sesión siguiente si ya hay
            # ganancia acumulada desde la entrada.
            if is_first_bar_of_day[i] and i > entry_idx:
                cum_ret = close[i] / entry_price - 1.0
                if cum_ret > 0:
                    do_exit = True

            # Salida forzosa al llegar a hold_bars barras tras la entrada.
            if bars_since_entry >= hold_bars:
                do_exit = True

            # Stop adicional por ATR calculado EN la barra de entrada.
            if not np.isnan(entry_atr) and close[i] < entry_price - stop_atr * entry_atr:
                do_exit = True

            if do_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_idx = -1
                bars_since_entry = 0
                continue

        if not in_position and candidate_entry[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i]
            entry_idx = i
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits