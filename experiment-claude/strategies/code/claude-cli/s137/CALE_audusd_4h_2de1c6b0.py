import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ultimas_barras": (3, 15, "int"),
    "umbral_debilidad": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, ultimas_barras, umbral_debilidad, n_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    ret_n = close - close.shift(ultimas_barras)
    max_n = close.rolling(ultimas_barras, min_periods=ultimas_barras).max()

    iso = df.index.isocalendar()
    week_id_vals = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    week_id = pd.Series(week_id_vals.values, index=df.index)

    is_week_start = week_id.ne(week_id.shift(1))
    is_week_start.iloc[0] = False

    # Valores de la semana previa YA cerrada, congelados en el último bar
    # cerrado antes del actual (shift(1)): nunca se usa el propio bar actual
    # ni información de la semana en curso.
    ret_prev_week = ret_n.shift(1)
    atr_prev_week = atr.shift(1)
    max_prev_week = max_n.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n"] = ret_n
    out["max_n"] = max_n
    out["week_id"] = week_id
    out["is_week_start"] = is_week_start.astype(float)
    out["ret_prev_week"] = ret_prev_week
    out["atr_prev_week"] = atr_prev_week
    out["max_prev_week"] = max_prev_week
    out["debilidad_umbral"] = -umbral_debilidad * atr_prev_week
    return out


def generate_signals(df, ultimas_barras, umbral_debilidad, n_atr, hold_bars):
    ind = indicators(df, ultimas_barras, umbral_debilidad, n_atr, hold_bars)

    is_week_start = ind["is_week_start"] > 0.5
    valid = ind["atr_prev_week"].notna() & ind["ret_prev_week"].notna()
    weakness = ind["ret_prev_week"] < ind["debilidad_umbral"]

    entries = (is_week_start & weakness & valid).fillna(False)

    # Barras transcurridas desde la última entrada (0 en la propia barra de
    # entrada). El bar de entrada define el arranque de un nuevo grupo vía
    # cumsum, y cumcount cuenta las barras dentro de cada grupo.
    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount()
    has_entry_before = entry_group > 0

    exit_time = (bars_since_entry == hold_bars) & has_entry_before
    exit_target = (df["close"] > ind["max_prev_week"]).fillna(False)

    exits = (exit_time | exit_target).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits