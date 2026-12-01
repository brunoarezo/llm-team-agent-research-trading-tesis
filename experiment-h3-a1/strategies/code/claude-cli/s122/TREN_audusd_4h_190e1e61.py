import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (15, 90, "int"),
    "fast_ma": (5, 30, "int"),
    "persist": (2, 20, "int"),
    "slope_n": (2, 20, "int"),
}


def indicators(df, slow_ma, fast_ma, persist, slope_n):
    close = df["close"]

    fast_ma_series = close.rolling(fast_ma).mean()
    slow_ma_series = close.rolling(slow_ma).mean()

    # Pendiente de la media larga: valor actual menos valor de hace slope_n barras.
    slope = slow_ma_series - slow_ma_series.shift(slope_n)

    # Racha de barras consecutivas con cierre por encima de la media larga.
    above = close > slow_ma_series
    blocks = (above != above.shift()).cumsum()
    streak_raw = above.groupby(blocks).cumcount() + 1
    streak = streak_raw.where(above, 0)

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma_series,
            "slow_ma": slow_ma_series,
            "slope": slope,
            "streak_above_slow": streak,
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_ma, fast_ma, persist, slope_n):
    ind = indicators(df, slow_ma, fast_ma, persist, slope_n)
    close = df["close"]

    fast_ma_series = ind["fast_ma"]
    slow_ma_series = ind["slow_ma"]
    slope = ind["slope"]
    streak = ind["streak_above_slow"]

    # Condición de tendencia sostenida: persistencia mínima sobre la media larga
    # y pendiente positiva de esa media.
    cond = (streak >= persist) & (slope > 0)
    cond = cond.fillna(False)

    # Entrada solo en la primera barra que cumple ambas condiciones (flanco de
    # subida), evitando repetir la señal mientras la tendencia sigue vigente.
    prev_cond = cond.shift(1).fillna(False)
    entries = cond & (~prev_cond)

    # Salida por cruce rápido: el cierre cae por debajo de la media rápida o de
    # la media lenta, lo que ocurra antes.
    exits = (close < fast_ma_series) | (close < slow_ma_series)
    exits = exits.fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits