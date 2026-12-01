import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 30, "int"),
    "umbral_rango": (1.3, 2.5, "float"),
    "posicion_cierre": (0.2, 0.5, "float"),
    "objetivo_atr": (0.4, 1.5, "float"),
    "stop_atr": (0.5, 2.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_periodo, umbral_rango, posicion_cierre, objetivo_atr, stop_atr):
    hour = df.index.hour

    true_range = _true_range(df)
    atr = true_range.rolling(atr_periodo, min_periods=atr_periodo).mean()

    # Barra de apertura del cash americano: primera hora >= 13:30 UTC -> barra de 13:00 UTC (1h)
    is_open_bar = (hour == 13)
    is_close_bar = (hour == 19)

    # Rango verdadero y posición del cierre dentro del rango, agregados por día de calendario
    date = df.index.normalize()
    day_high = df["high"].groupby(date).cummax()
    day_low = df["low"].groupby(date).cummin()
    day_range = day_high - day_low

    # Rango final del día anterior completo y su posición de cierre: se toma el
    # último valor observado de cada día (equivalente al cierre de sesión),
    # y se usa desplazado un día completo (shift por grupo de fecha) para no
    # mirar el día en curso.
    daily_range = day_range.groupby(date).transform("last")
    daily_close_pos_raw = (df["close"] - day_low) / day_range.replace(0, np.nan)
    daily_close_pos = daily_close_pos_raw.groupby(date).transform("last")

    # Serie diaria única (una fila por día) para poder desplazarla sin usar
    # información futura: nos quedamos con el último registro de cada día.
    daily_table = pd.DataFrame({
        "range": daily_range,
        "close_pos": daily_close_pos,
    })
    daily_unique = daily_table.groupby(date).last()
    daily_unique["range_ma20"] = daily_unique["range"].rolling(20, min_periods=20).mean()
    # Referencia del día anterior (solo información ya cerrada)
    prev_range = daily_unique["range"].shift(1)
    prev_range_ma20 = daily_unique["range_ma20"].shift(1)
    prev_close_pos = daily_unique["close_pos"].shift(1)

    prev_range_expansion = prev_range / prev_range_ma20.replace(0, np.nan)

    # Propagar los valores diarios (calculados con info hasta el día anterior)
    # a todas las barras intradía del día siguiente.
    map_expansion = prev_range_expansion.reindex(date).to_numpy()
    map_close_pos = prev_close_pos.reindex(date).to_numpy()

    prev_day_range_expansion = pd.Series(map_expansion, index=df.index)
    prev_day_close_position = pd.Series(map_close_pos, index=df.index)

    out = pd.DataFrame({
        "atr": atr,
        "is_open_bar": is_open_bar,
        "is_close_bar": is_close_bar,
        "prev_day_range_expansion": prev_day_range_expansion,
        "prev_day_close_position": prev_day_close_position,
        "umbral_rango": umbral_rango,
        "posicion_cierre": posicion_cierre,
        "objetivo_atr": objetivo_atr,
        "stop_atr": stop_atr,
    }, index=df.index)
    return out


def generate_signals(df, atr_periodo, umbral_rango, posicion_cierre, objetivo_atr, stop_atr):
    ind = indicators(df, atr_periodo, umbral_rango, posicion_cierre, objetivo_atr, stop_atr)

    atr = ind["atr"]

    setup_valido = (
        (ind["prev_day_range_expansion"] > umbral_rango)
        & (ind["prev_day_close_position"] < posicion_cierre)
    )

    entries = ind["is_open_bar"] & setup_valido & atr.notna()

    n = len(df)
    entries_arr = entries.to_numpy()
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = atr.to_numpy()
    is_close_bar_arr = ind["is_close_bar"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            target = entry_price + objetivo_atr * entry_atr
            stop = entry_price - stop_atr * entry_atr

            hit_target = high[i] >= target
            hit_stop = low[i] <= stop
            hit_close = is_close_bar_arr[i]

            if hit_target or hit_stop or hit_close:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits