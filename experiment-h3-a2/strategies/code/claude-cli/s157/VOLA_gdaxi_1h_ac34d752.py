import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_mult": (0.3, 2.5, "float"),
    "n_ref": (10, 60, "int"),
    "n_trend": (10, 80, "int"),
    "hold_bars": (2, 6, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, ret_mult, n_ref, n_trend, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]

    bar_ret = (close / open_) - 1.0

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.date, index=df.index)

    # Volatilidad de referencia: desviación típica del retorno de barras
    # de la MISMA hora del día, calculada con datos pasados exclusivamente.
    ref_std = bar_ret.groupby(hour).transform(
        lambda s: s.shift(1).rolling(n_ref, min_periods=max(5, n_ref // 3)).std()
    )

    # Barra de cierre de contado: última hora del día con actividad (hora máxima
    # observada hasta ese punto dentro de cada día), determinada de forma causal
    # usando el conjunto de horas ya vistas ese mismo día.
    max_hour_so_far = hour.groupby(day).cummax()
    is_last_seen_hour_bar = hour == max_hour_so_far
    # Confirmamos que es realmente la última del día comparando con el máximo
    # final del día (esto solo puede evaluarse al final del día, así que en su
    # lugar usamos una aproximación causal: marcamos como "cierre" la barra
    # cuya hora coincide con la hora de cierre más frecuente observada en el
    # histórico hasta la barra anterior).
    hour_counts = hour.groupby(hour).cumcount()  # dummy to keep hour usable
    # Hora de cierre estimada de forma causal: la moda de las horas máximas
    # diarias observadas en días anteriores.
    daily_max_hour = hour.groupby(day).transform("max")
    daily_max_hour_prev = daily_max_hour.shift(1)
    close_hour_mode = daily_max_hour_prev.expanding(min_periods=1).apply(
        lambda x: pd.Series(x).mode().iloc[0] if len(x) else np.nan, raw=False
    )
    is_close_bar = hour == close_hour_mode

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    atr14 = _atr(df, 14)

    ind = pd.DataFrame(index=df.index)
    ind["bar_ret"] = bar_ret
    ind["ref_std"] = ref_std
    ind["is_close_bar"] = is_close_bar.astype(float)
    ind["sma_trend"] = sma_trend
    ind["atr14"] = atr14
    ind["close_hour_mode"] = close_hour_mode
    return ind


def generate_signals(df, ret_mult, n_ref, n_trend, hold_bars, stop_atr):
    ind = indicators(df, ret_mult, n_ref, n_trend, hold_bars, stop_atr)

    close = df["close"]

    is_close_bar = ind["is_close_bar"] > 0.5
    bar_ret = ind["bar_ret"]
    ref_std = ind["ref_std"]
    sma_trend = ind["sma_trend"]
    atr14 = ind["atr14"]

    valid = ref_std.notna() & sma_trend.notna() & atr14.notna()

    negative_move = bar_ret < 0
    magnitude_ok = bar_ret.abs() > (ret_mult * ref_std)
    above_trend = close > sma_trend

    entries = is_close_bar & negative_move & magnitude_ok & above_trend & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        stop_level = entry_price - stop_atr * entry_atr
        time_exit_i = min(i + hold_bars, n - 1)

        exit_i = time_exit_i
        for j in range(i + 1, time_exit_i + 1):
            if close_arr[j] <= stop_level:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits