import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 8, "int"),        # nº de barras de 30min que forman el rango de apertura
    "buffer": (0.0, 1.0, "float"),   # múltiplo de ATR14 exigido por encima del máximo del rango
    "rango_max": (0.3, 3.0, "float"),# rango de apertura máximo permitido, en múltiplos de ATR diario
    "tp_atr": (1.0, 6.0, "float"),   # objetivo de beneficio en múltiplos de ATR14 desde la entrada
}


def _session_key(df):
    # Clave de sesión = fecha calendario de cada barra (asume que el dataframe
    # ya contiene solo barras de la sesión americana, típico en datos intradía).
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, or_bars, buffer, rango_max, tp_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session = _session_key(df)
    bar_num = df.groupby(session).cumcount()
    formed = bar_num >= or_bars

    # ATR intradía (14 barras de 30min), totalmente causal
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Rango de apertura: máximo/mínimo de las primeras or_bars barras ya
    # cerradas de cada sesión. Se calcula un único valor por sesión (usa solo
    # esas barras) y se expone únicamente a partir de que ese rango ya cerró
    # (bar_num >= or_bars); antes de eso queda en NaN para no filtrar
    # información todavía no formada.
    or_high_mask = high.where(bar_num < or_bars)
    or_low_mask = low.where(bar_num < or_bars)
    or_high_bcast = or_high_mask.groupby(session).transform("max")
    or_low_bcast = or_low_mask.groupby(session).transform("min")
    or_high = or_high_bcast.where(formed)
    or_low = or_low_bcast.where(formed)

    # ATR diario "reciente": calculado con velas diarias derivadas de las
    # 30min, usando solo días ya completados antes de la sesión actual.
    daily = df.groupby(session).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    daily_prev_close = daily["close"].shift(1)
    daily_tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - daily_prev_close).abs(),
            (daily["low"] - daily_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    daily_atr = daily_tr.rolling(14, min_periods=14).mean().shift(1)
    atr_daily = session.map(daily_atr)

    range_ratio = (or_high - or_low) / atr_daily
    breakout_threshold = or_high + buffer * atr14
    breakout_dist = close - breakout_threshold

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "or_high": or_high,
            "or_low": or_low,
            "atr_daily": atr_daily,
            "range_ratio": range_ratio,
            "breakout_dist": breakout_dist,
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, buffer, rango_max, tp_atr):
    ind = indicators(df, or_bars, buffer, rango_max, tp_atr)
    atr14 = ind["atr14"]
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    range_ratio = ind["range_ratio"]

    session = _session_key(df)
    bar_num = df.groupby(session).cumcount()
    session_size = df.groupby(session)["close"].transform("size")
    is_session_end = bar_num == (session_size - 1)

    valid = or_high.notna() & atr14.notna() & range_ratio.notna()
    breakout = (df["close"] - or_high) > (buffer * atr14)
    range_ok = range_ratio < rango_max
    raw_entry = breakout & range_ok & valid

    # una sola entrada por sesión: la primera barra que cumple la condición
    entry_cum = raw_entry.groupby(session).cumsum()
    entries = raw_entry & (entry_cum == 1)

    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    or_low_vals = or_low.to_numpy()
    atr14_vals = atr14.to_numpy()
    end_vals = is_session_end.to_numpy()
    entry_vals = entries.to_numpy()
    n = len(df)

    starts = np.where(bar_num.to_numpy() == 0)[0].tolist()
    starts.append(n)

    for si in range(len(starts) - 1):
        start = starts[si]
        end = starts[si + 1]
        seg_entries = np.where(entry_vals[start:end])[0]
        if len(seg_entries) == 0:
            continue
        e_pos = start + int(seg_entries[0])
        entry_price = close_vals[e_pos]
        tp_price = entry_price + tp_atr * atr14_vals[e_pos]

        exit_pos = None
        for j in range(e_pos + 1, end):
            if close_vals[j] < or_low_vals[j] or close_vals[j] >= tp_price or end_vals[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end - 1  # salida forzada de seguridad al cierre de sesión

        exits.iloc[exit_pos] = True

    return entries, exits