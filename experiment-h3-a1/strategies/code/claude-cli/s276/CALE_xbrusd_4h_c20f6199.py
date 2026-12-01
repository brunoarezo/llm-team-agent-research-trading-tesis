import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pos": (0.2, 0.8, "float"),
    "hold_bars": (1, 12, "int"),
}


def _prev_week_stats(df):
    """
    Calcula, para cada barra, la posicion del cierre de la SEMANA ANTERIOR
    (ya completamente cerrada) dentro de su propio rango high-low, junto con
    el low y high de esa semana anterior. El valor es constante durante toda
    la semana en curso porque solo depende de datos de la semana previa,
    que ya terminó antes de que empezara la semana actual: no hay forma de
    que una barra "vea" datos de su propia semana todavía sin cerrar.
    """
    iso = df.index.isocalendar()
    week_key = (iso["year"].astype("int64") * 100 + iso["week"].astype("int64"))
    week_key = pd.Series(week_key.values, index=df.index)

    weekly_high = df["high"].groupby(week_key).max()
    weekly_low = df["low"].groupby(week_key).min()
    weekly_close = df["close"].groupby(week_key).last()

    # shift(1) sobre la serie ya agregada por semana: para la semana actual
    # usamos el agregado de la semana INMEDIATAMENTE ANTERIOR, nunca el de
    # la propia semana en curso (eso sería mirar datos aun no cerrados).
    prev_weekly_high = weekly_high.shift(1)
    prev_weekly_low = weekly_low.shift(1)
    prev_weekly_close = weekly_close.shift(1)

    prev_week_high = week_key.map(prev_weekly_high)
    prev_week_low = week_key.map(prev_weekly_low)
    prev_week_close = week_key.map(prev_weekly_close)

    week_range = prev_week_high - prev_week_low
    pos = (prev_week_close - prev_week_low) / week_range.replace(0.0, np.nan)

    is_first_bar_of_week = (week_key != week_key.shift(1)).astype(float)

    return week_key, prev_week_high, prev_week_low, prev_week_close, pos, is_first_bar_of_week


def indicators(df, umbral_pos, hold_bars):
    week_key, prev_week_high, prev_week_low, prev_week_close, pos, is_first_bar_of_week = _prev_week_stats(df)

    out = pd.DataFrame(index=df.index)
    out["week_key"] = week_key.astype(float)
    out["prev_week_high"] = prev_week_high
    out["prev_week_low"] = prev_week_low
    out["prev_week_close"] = prev_week_close
    out["pos_prev_week"] = pos
    out["is_first_bar_of_week"] = is_first_bar_of_week
    return out


def generate_signals(df, umbral_pos, hold_bars):
    ind = indicators(df, umbral_pos, hold_bars)

    is_first_bar = ind["is_first_bar_of_week"] > 0.5
    pos = ind["pos_prev_week"]
    prev_week_low = ind["prev_week_low"]

    # Señal candidata: solo en la primera barra de 4h de una semana nueva,
    # condicionada a que el cierre de la semana previa (ya cerrada) haya
    # quedado en la mitad baja de su rango.
    raw_entry = is_first_bar & pos.notna() & (pos < umbral_pos)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = df["close"].to_numpy()
    prev_low_arr = prev_week_low.to_numpy()

    in_position = False
    entry_idx = -1
    invalidation_level = np.nan

    for i in range(n):
        if in_position:
            # Barra actual i: solo usamos close_arr[i] (barra ya cerrada
            # en el momento de evaluar) y datos fijados en el momento de
            # la entrada (invalidation_level, entry_idx). Nada futuro.
            bars_held = i - entry_idx
            if close_arr[i] < invalidation_level or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
        else:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                # Nivel de invalidación = low de la semana previa que
                # motivó la entrada, fijado en el momento de entrar.
                invalidation_level = prev_low_arr[i]

    return entries, exits