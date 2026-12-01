import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r": (2, 8, "int"),
    "v": (1.0, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}

# Hora de cierre de la sesión vespertina de Tokio (aprox. 15:00 JST).
# Con barras de 30min, la última barra completa empieza a las 14:30.
# Es un dato fijo del instrumento (no un parámetro libre) y se lee
# únicamente del timestamp de la propia barra, nunca de barras futuras.
SESSION_END_TIME = pd.Timestamp("14:30").time()


def indicators(df, r, v, atr_period, atr_mult):
    day = pd.Series(df.index.normalize(), index=df.index)
    bar_num = df.groupby(day).cumcount()

    # Rango de apertura: max/min de las primeras r barras del día.
    # Se calcula de forma causal: cummax/cummin dentro del día y luego
    # forward-fill (nunca hacia atrás) para que quede disponible en las
    # barras posteriores del mismo día.
    high_in_range = df["high"].where(bar_num < r)
    low_in_range = df["low"].where(bar_num < r)
    or_high = high_in_range.groupby(day).cummax().groupby(day).ffill()
    or_low = low_in_range.groupby(day).cummin().groupby(day).ffill()

    vol_ma = df["volume"].rolling(20, min_periods=20).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(
        {
            "bar_num": bar_num,
            "or_high": or_high,
            "or_low": or_low,
            "vol_ma": vol_ma,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, r, v, atr_period, atr_mult):
    ind = indicators(df, r, v, atr_period, atr_mult)
    day = df.index.normalize()

    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()
    bar_num = ind["bar_num"].to_numpy()
    or_high = ind["or_high"].to_numpy()
    or_low = ind["or_low"].to_numpy()
    vol_ma = ind["vol_ma"].to_numpy()
    atr = ind["atr"].to_numpy()
    day_vals = day.to_numpy()
    time_vals = df.index.time

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    trade_high = -np.inf
    current_day = None

    for i in range(n):
        # Nuevo día de sesión: cualquier posición debe haberse cerrado ya
        # por el corte horario de la barra anterior; solo reseteamos estado.
        if day_vals[i] != current_day:
            current_day = day_vals[i]
            in_position = False
            trade_high = -np.inf

        if not in_position:
            range_ready = (
                bar_num[i] >= r
                and not np.isnan(or_high[i])
                and not np.isnan(vol_ma[i])
            )
            if (
                range_ready
                and close[i] > or_high[i]
                and volume[i] > v * vol_ma[i]
            ):
                entries[i] = True
                in_position = True
                trade_high = close[i]
        else:
            trade_high = max(trade_high, close[i])
            hit_stop = close[i] < or_low[i]
            hit_trailing = (not np.isnan(atr[i])) and (
                close[i] < trade_high - atr_mult * atr[i]
            )
            hit_session_end = time_vals[i] >= SESSION_END_TIME

            if hit_stop or hit_trailing or hit_session_end:
                exits[i] = True
                in_position = False
                trade_high = -np.inf

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s