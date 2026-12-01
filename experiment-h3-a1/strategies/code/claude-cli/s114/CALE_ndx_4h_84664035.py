import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),        # periodo de la media de cierres (en barras de 4h) para el filtro de tendencia
    "ret_cap": (0.01, 0.08, "float"),  # retorno máximo permitido de la semana en curso para poder comprar el viernes
    "hold_bars": (2, 12, "int"),    # barras de 4h que se mantiene la posición tras la entrada del viernes
    "stop_pct": (0.01, 0.10, "float"), # stop de pérdida porcentual desde el precio de entrada
}


def indicators(df, ma_n, ret_cap, hold_bars, stop_pct):
    """
    Valores continuos intermedios:
      - ma: media móvil de `ma_n` cierres (filtro de tendencia).
      - dist_to_ma: distancia relativa del cierre a esa media.
      - ret_week: retorno acumulado de la semana ISO en curso hasta la barra actual.
      - is_last_friday_bar: 1 si la barra es la última barra de 4h del viernes
        (la siguiente barra de la rejilla de 4h cae ya en sábado), 0 en otro caso.
        Se calcula solo con la marca temporal de la propia barra (índice + 4h),
        nunca mirando la barra siguiente del DataFrame.
    """
    close = df["close"]
    idx = df.index

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    dist_to_ma = close / ma - 1.0

    # Identificador de semana ISO (año*100 + semana), calculado solo con el índice.
    iso = idx.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)

    # Apertura de la semana = primer cierre observado en esa semana (dato ya pasado
    # o presente respecto de cualquier barra de esa misma semana, nunca futuro).
    week_open = close.groupby(week_key).transform("first")
    ret_week = close / week_open - 1.0

    # La rejilla de 4h es fija: sumar 4h a la marca temporal de la barra actual
    # dice a qué día caería el siguiente slot, sin usar ninguna fila futura del df.
    next_slot_dow = (idx + pd.Timedelta(hours=4)).dayofweek
    is_last_friday_bar = ((idx.dayofweek == 4) & (next_slot_dow == 5)).astype(int)
    is_last_friday_bar = pd.Series(is_last_friday_bar, index=idx)

    out = pd.DataFrame(
        {
            "ma": ma,
            "dist_to_ma": dist_to_ma,
            "ret_week": ret_week,
            "is_last_friday_bar": is_last_friday_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df, ma_n, ret_cap, hold_bars, stop_pct):
    ind = indicators(df, ma_n, ret_cap, hold_bars, stop_pct)
    close = df["close"]
    n = len(df)

    ma = ind["ma"]
    ret_week = ind["ret_week"]
    is_last_friday_bar = ind["is_last_friday_bar"]

    entry_cond = (
        (is_last_friday_bar == 1)
        & ma.notna()
        & (close > ma)
        & (ret_week < ret_cap)
    ).values

    close_vals = close.values
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            cur_ret = close_vals[i] / entry_price - 1.0
            if bars_since_entry >= hold_bars or cur_ret <= -stop_pct:
                exits_vals[i] = True
                in_position = False

        if not in_position and entry_cond[i]:
            entries_vals[i] = True
            in_position = True
            entry_price = close_vals[i]
            bars_since_entry = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits