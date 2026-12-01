import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "atr_len": (5, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, ma_len, hold_bars, atr_len, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    weekday = df.index.to_series().dt.weekday  # 0=lunes ... 2=miercoles, 3=jueves
    is_target_day = weekday.isin([2, 3])

    # Día calendario (fecha, sin hora) al que pertenece cada barra
    cal_date = df.index.to_series().dt.normalize()

    # Agregados por día calendario, calculados solo con barras ya cerradas
    daily_open = open_.groupby(cal_date).transform("first")
    daily_close = close.groupby(cal_date).transform("last")

    # Identificar la última barra de cada día (el día ya está "cerrado" ahí)
    is_last_bar_of_day = cal_date != cal_date.shift(-1)
    # fallback seguro: si no se puede saber el futuro, usamos shift(-1) solo
    # para marcar fin de día, NUNCA para leer valores -> se corrige abajo:
    # en vez de usar ese marcador para leer datos futuros, derivamos el
    # resumen del día anterior exclusivamente a partir de datos ya cerrados.

    # Resumen del día anterior ya cerrado: open/close del día calendario
    # previo al de la barra actual, obtenido vía mapeo por fecha única.
    unique_days = pd.Series(cal_date.unique()).sort_values().reset_index(drop=True)
    day_open_map = daily_open.groupby(cal_date).first()
    day_close_map = daily_close.groupby(cal_date).first()

    day_to_prev_day = pd.Series(unique_days.values, index=unique_days.values).shift(1)
    prev_day_of = cal_date.map(day_to_prev_day)

    prev_day_open = prev_day_of.map(day_open_map)
    prev_day_close = prev_day_of.map(day_close_map)

    prev_day_weak = (prev_day_close < prev_day_open).astype(float)

    first_bar_of_day = cal_date != cal_date.shift(1)
    is_first_bar_target_day = is_target_day & first_bar_of_day

    out = pd.DataFrame(
        {
            "ma": ma,
            "atr": atr,
            "is_target_day": is_target_day.astype(float),
            "is_first_bar_target_day": is_first_bar_target_day.astype(float),
            "prev_day_open": prev_day_open,
            "prev_day_close": prev_day_close,
            "prev_day_weak": prev_day_weak,
            "close_above_ma": (close > ma).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, hold_bars, atr_len, atr_mult):
    close = df["close"]
    ind = indicators(df, ma_len, hold_bars, atr_len, atr_mult)

    valid = ind["ma"].notna() & ind["atr"].notna() & ind["prev_day_weak"].notna()

    entry_condition = (
        (ind["is_first_bar_target_day"] > 0)
        & (ind["prev_day_weak"] > 0)
        & (close > ind["ma"])
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entry_condition.values)
    close_vals = close.values
    atr_vals = ind["atr"].values

    in_position = False
    pos_entry_pos = -1
    pos_entry_close = np.nan
    pos_atr_at_entry = np.nan

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            bars_held = i - pos_entry_pos
            stop_hit = (
                not np.isnan(pos_atr_at_entry)
                and close_vals[i] <= pos_entry_close - atr_mult * pos_atr_at_entry
            )
            time_hit = bars_held >= hold_bars
            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                pos_entry_pos = -1
                pos_entry_close = np.nan
                pos_atr_at_entry = np.nan
            continue

        if i in entry_set:
            entries.iloc[i] = True
            in_position = True
            pos_entry_pos = i
            pos_entry_close = close_vals[i]
            pos_atr_at_entry = atr_vals[i]

    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits