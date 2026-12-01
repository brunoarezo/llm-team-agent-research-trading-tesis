import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_horas": (1, 6, "int"),
    "ma_n": (20, 100, "int"),
    "rango_max_atr": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, k_horas, ma_n, rango_max_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hours = pd.Series(df.index.hour, index=df.index)

    # Media histórica expansiva del volumen de tics para la hora del día de
    # cada barra, usando SOLO barras anteriores de esa misma hora
    # (shift(1) dentro de cada grupo de hora antes de expandir).
    own_hour_avg = volume.groupby(hours).transform(
        lambda s: s.shift(1).expanding().mean()
    )

    # Tabla causal: para cada hora del día, el último valor conocido (a esa
    # altura del tiempo) de su media expansiva. Se propaga hacia adelante
    # (ffill) para poder comparar, en cada barra, la actividad relativa de
    # TODAS las horas usando únicamente información ya observada.
    table = pd.DataFrame(index=df.index)
    for h in range(24):
        col = own_hour_avg.where(hours == h)
        table[h] = col.ffill()

    rank_table = table.rank(axis=1, method="min")
    n = len(df)
    hour_idx = hours.values.astype(int)
    row_idx = np.arange(n)
    rank_own_hour = pd.Series(
        rank_table.values[row_idx, hour_idx], index=df.index
    )

    # Filtro de tendencia larga.
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # ATR(14) clásico (media simple del rango verdadero).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    bar_range = high - low

    out = pd.DataFrame(index=df.index)
    out["own_hour_avg_volume"] = own_hour_avg
    out["rank_own_hour"] = rank_own_hour
    out["ma"] = ma
    out["atr14"] = atr14
    out["bar_range"] = bar_range
    return out


def generate_signals(df, k_horas, ma_n, rango_max_atr, hold_bars):
    ind = indicators(
        df,
        k_horas=k_horas,
        ma_n=ma_n,
        rango_max_atr=rango_max_atr,
        hold_bars=hold_bars,
    )
    close = df["close"]

    is_low_activity_hour = ind["rank_own_hour"] <= k_horas
    trend_ok = close > ind["ma"]
    range_ok = ind["bar_range"] <= (rango_max_atr * ind["atr14"])

    entries = (is_low_activity_hour & trend_ok & range_ok).fillna(False)
    entries = entries.astype(bool)

    # Salida puramente temporal: hold_bars barras de 2h después de la entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits