import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (1, 6, "int"),
    "buf": (0.05, 0.6, "float"),
}


def _week_id(index):
    # Semana natural ISO (lunes-domingo), como entero año*100+semana
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, w, buf):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    week_id = _week_id(df.index)

    # Maximo de high por semana natural
    week_high = high.groupby(week_id).transform("max")

    # Al detectar el cambio de semana, "cerramos" la semana anterior: para
    # cada barra, necesitamos el maximo de high de las w semanas naturales
    # anteriores ya cerradas. Construimos la serie de maximos por semana
    # (una fila por semana), la desplazamos (shift) para excluir la semana
    # en curso, y tomamos el maximo rodante de las w semanas previas.
    week_max_series = high.groupby(week_id).max()  # index: week_id, ordenado por aparicion
    week_max_series = week_max_series.sort_index()

    # Maximo rodante de las w semanas cerradas anteriores (sin incluir la actual)
    rolling_w_max = week_max_series.rolling(window=w, min_periods=w).max()
    # level de la semana X = rolling_w_max calculado con semanas [X-w, X-1]
    # por eso desplazamos una posicion (shift(1)) respecto al propio indice de semanas
    level_by_week = rolling_w_max.shift(1)

    # Mapear ese nivel (congelado al empezar cada semana) a cada barra de la semana
    level = week_id.map(level_by_week)
    level = pd.Series(level.values, index=df.index)

    # True range y ATR20 rezagado a t-1 (no incluye la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()
    atr20_lag = atr20.shift(1)

    threshold = level + buf * atr20_lag

    out = pd.DataFrame(
        {
            "level": level,
            "atr20_lag": atr20_lag,
            "threshold": threshold,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, buf):
    ind = indicators(df, w, buf)
    level = ind["level"]
    threshold = ind["threshold"]
    close = df["close"]

    valid = level.notna() & threshold.notna()

    breakout = (close > threshold) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    max_hold = 30  # constante escrita: ~1 semana de broker en barras de 4h

    close_vals = close.values
    level_vals = level.values
    breakout_vals = breakout.values

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            lvl = level_vals[i]
            lost_level = (not np.isnan(lvl)) and (close_vals[i] < lvl)
            timed_out = bars_in_trade >= max_hold
            if lost_level or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits