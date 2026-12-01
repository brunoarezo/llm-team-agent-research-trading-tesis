import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (0.8, 1.8, "float"),
    "vol_lookback_days": (10, 40, "int"),
    "atr_period": (10, 30, "int"),
    "atr_mult": (0.5, 2.0, "float"),
}


def _prior_close_2330(df):
    # Cierre de la barra de las 23:30 del día anterior (fin de la sesión de
    # contado de Tokio del día previo), propagado hacia adelante sin usar
    # información futura: se toma el último close conocido en cada barra de
    # las 23:30 y se rellena hacia adelante (ffill), nunca hacia atrás.
    is_2330 = df.index.time == pd.Timestamp("23:30").time()
    marker = df["close"].where(is_2330)
    return marker.ffill()


def indicators(df, vol_mult, vol_lookback_days, atr_period, atr_mult):
    idx = df.index
    time_of_day = idx.time

    # Retorno acumulado de la sesión de Tokio hasta la barra actual, respecto
    # al cierre de las 23:30 del día anterior.
    prior_close = _prior_close_2330(df)
    session_return = df["close"] / prior_close - 1.0

    # Volumen de tics: suma de las últimas 4 barras de 30min (2 horas).
    vol_sum_4 = df["volume"].rolling(window=4, min_periods=4).sum()

    # Media histórica de ese volumen de 4 barras, calculada solo con
    # observaciones de la misma franja horaria (misma hora:minuto) en los
    # últimos N días, sin mirar al futuro: se agrupa por hora del día y se
    # aplica una media móvil causal sobre esa subserie.
    df_tmp = pd.DataFrame({"vol_sum_4": vol_sum_4}, index=idx)
    df_tmp["time"] = time_of_day
    vol_avg_same_time = (
        df_tmp.groupby("time")["vol_sum_4"]
        .apply(lambda s: s.shift(1).rolling(window=vol_lookback_days, min_periods=5).mean())
    )
    # El groupby-apply devuelve un índice multi-nivel (time, orig_index) o
    # reordenado; reindexamos explícitamente al índice original del df.
    vol_avg_same_time.index = vol_avg_same_time.index.droplevel(0)
    vol_avg_same_time = vol_avg_same_time.reindex(idx)

    vol_ratio = vol_sum_4 / vol_avg_same_time

    # ATR de 20 barras de 30min (parametrizable), causal.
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

    # Marca de barra objetivo de entrada (06:00, cierre de contado Tokio) y
    # de salida (09:30, tras apertura europea).
    is_entry_time = pd.Series(time_of_day == pd.Timestamp("06:00").time(), index=idx)
    is_exit_time = pd.Series(time_of_day == pd.Timestamp("09:30").time(), index=idx)

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "vol_sum_4": vol_sum_4,
            "vol_avg_same_time": vol_avg_same_time,
            "vol_ratio": vol_ratio,
            "atr": atr,
            "prior_close_2330": prior_close,
            "is_entry_time": is_entry_time,
            "is_exit_time": is_exit_time,
        },
        index=idx,
    )
    return out


def generate_signals(df, vol_mult, vol_lookback_days, atr_period, atr_mult):
    ind = indicators(df, vol_mult, vol_lookback_days, atr_period, atr_mult)

    weak_session = ind["session_return"] < 0.0
    heavy_flow = ind["vol_ratio"] > vol_mult

    entries_raw = ind["is_entry_time"] & weak_session & heavy_flow
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    recover_level = np.nan

    close_vals = df["close"].values
    high_vals = df["high"].values
    low_vals = df["low"].values
    atr_vals = ind["atr"].values
    prior_close_vals = ind["prior_close_2330"].values
    is_exit_time_vals = ind["is_exit_time"].values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i] and not np.isnan(atr_vals[i]) and not np.isnan(prior_close_vals[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                stop_price = entry_price - atr_mult * atr_vals[i]
                recover_level = prior_close_vals[i]
        else:
            # Salida por stop: mínimo de la barra actual perfora el stop.
            hit_stop = low_vals[i] <= stop_price
            # Take profit: el precio recupera el cierre del día anterior.
            hit_tp = high_vals[i] >= recover_level
            # Salida temporal: cierre de la barra de las 09:30.
            hit_time = bool(is_exit_time_vals[i])

            if hit_stop or hit_tp or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                recover_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits