import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_atr": (0.0, 1.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "n_tendencia": (100, 300, "int"),
    "hold_bars": (5, 20, "int"),
    "atr_period": (20, 80, "int"),
}


def _trading_day_groups(df):
    """Etiqueta cada barra con el 'dia de sesion' al que pertenece.

    Las barras nocturnas (22:00-23:59) se asignan al dia siguiente para que
    queden agrupadas junto con las barras 00:00-06:00 del mismo rango
    nocturno que precede a la apertura europea de ese dia.
    """
    idx = df.index
    tm = idx.hour * 60 + idx.minute
    base_day = pd.Series(idx.normalize(), index=idx)
    trading_day = base_day.where(tm < 22 * 60, base_day + pd.Timedelta(days=1))
    return trading_day, tm


def indicators(df, buffer_atr, stop_atr, n_tendencia, hold_bars, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # ATR(atr_period) causal (usa solo el cierre de la barra anterior)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    sma_trend = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    trading_day, tm = _trading_day_groups(df)

    # Rango nocturno 22:00-06:00 UTC, calculado de forma acumulada (cummin/
    # cummax) dentro de cada dia de sesion y luego propagado hacia adelante
    # (ffill) solo con datos ya conocidos: nunca usa barras futuras.
    night_mask = (tm >= 22 * 60) | (tm <= 6 * 60)
    night_low_raw = low.where(night_mask)
    night_high_raw = high.where(night_mask)

    night_low = night_low_raw.groupby(trading_day).cummin().ffill()
    night_high = night_high_raw.groupby(trading_day).cummax().ffill()
    night_mid = (night_low + night_high) / 2.0

    sweep_threshold = night_low - buffer_atr * atr
    stop_level = night_low - stop_atr * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma_trend": sma_trend,
            "night_low": night_low,
            "night_high": night_high,
            "night_mid": night_mid,
            "sweep_threshold": sweep_threshold,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, buffer_atr, stop_atr, n_tendencia, hold_bars, atr_period):
    ind = indicators(df, buffer_atr, stop_atr, n_tendencia, hold_bars, atr_period)

    trading_day, tm = _trading_day_groups(df)
    window_mask = (tm >= 7 * 60) & (tm <= 13 * 60)  # 07:00 a 13:00 UTC

    low = df["low"]
    close = df["close"]
    high = df["high"]

    night_low = ind["night_low"]
    sweep_threshold = ind["sweep_threshold"]
    sma_trend = ind["sma_trend"]

    valid = night_low.notna() & sweep_threshold.notna() & sma_trend.notna()

    # Barrido: penetra el minimo nocturno menos un buffer de ATR y recupera
    # dentro del rango en la misma barra cerrada.
    sweep_cond = (low < sweep_threshold) & (close > night_low)
    # Filtro de regimen: no comprar barridos que sean el primer tramo de una
    # tendencia bajista real.
    regime_cond = close > sma_trend

    raw_cond = window_mask & sweep_cond & regime_cond & valid

    # Un solo disparo por dia: solo la primera barra que cumple la condicion.
    day_cumsum = raw_cond.groupby(trading_day).cumsum()
    first_signal = raw_cond & (day_cumsum == 1)

    n = len(df)
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    night_mid_arr = ind["night_mid"].to_numpy()
    stop_level_arr = ind["stop_level"].to_numpy()
    signal_arr = first_signal.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    pending = False

    for i in range(n):
        # Ejecuta en la apertura de la barra siguiente a la senal detectada.
        if pending and not in_position:
            entries[i] = True
            in_position = True
            entry_i = i
        pending = False

        if in_position:
            bars_since_entry = i - entry_i
            mid = night_mid_arr[i]
            stop = stop_level_arr[i]

            hit_tp = (not np.isnan(mid)) and high_arr[i] >= mid
            hit_sl = (not np.isnan(stop)) and close_arr[i] < stop
            hit_timeout = bars_since_entry >= hold_bars

            if hit_tp or hit_sl or hit_timeout:
                exits[i] = True
                in_position = False
                entry_i = -1

        if (not in_position) and signal_arr[i]:
            pending = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s