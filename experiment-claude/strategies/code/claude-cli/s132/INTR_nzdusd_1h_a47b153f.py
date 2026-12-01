import pandas as pd
import numpy as np

PARAM_SPACE = {
    "offset_barras": (0, 6, "int"),
    "umbral_debilidad": (0.001, 0.02, "float"),
    "hold_bars": (4, 48, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _week_id(index):
    # Identificador de semana ISO (año, semana) como entero comparable/agrupable
    iso = index.isocalendar()
    return iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)


def indicators(df, offset_barras, umbral_debilidad, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_id = _week_id(df.index)
    week_id_s = pd.Series(week_id.values, index=df.index)

    # Primera barra de cada semana (marca de reapertura)
    is_first_of_week = week_id_s != week_id_s.shift(1)
    is_first_of_week.iloc[0] = True

    # Numero de orden dentro de la semana (0 = primera barra)
    # cumcount por grupo, sin usar información futura: solo depende de barras pasadas/actual
    bar_in_week = week_id_s.groupby(week_id_s).cumcount()
    bar_in_week = pd.Series(bar_in_week.values, index=df.index)

    # Close de la primera barra de la semana ACTUAL (propagado hacia adelante, solo con datos ya vistos)
    first_close_of_week = close.where(is_first_of_week).ffill()

    # Close de la primera y ultima barra de la semana PREVIA, disponibles solo
    # una vez que la semana previa esta completamente cerrada, es decir desde
    # que arranca la semana actual (primera barra de la semana actual).
    # Al llegar la primera barra de la semana actual, el "close" de la barra
    # anterior (shift(1)) es el ultimo close de la semana previa ya cerrada,
    # y el "first_close_of_week" de la barra anterior es el close de la
    # primera barra de esa semana previa.
    prev_week_last_close = close.shift(1).where(is_first_of_week).ffill()
    prev_week_first_close = first_close_of_week.shift(1).where(is_first_of_week).ffill()

    prev_week_return = prev_week_first_close / prev_week_last_close - 1.0

    # ATR(24) clasico con datos ya cerrados
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id_s
    out["bar_in_week"] = bar_in_week
    out["is_first_of_week"] = is_first_of_week
    out["prev_week_return"] = prev_week_return
    out["atr24"] = atr
    return out


def generate_signals(df, offset_barras, umbral_debilidad, hold_bars, stop_atr):
    ind = indicators(df, offset_barras, umbral_debilidad, hold_bars, stop_atr)
    close = df["close"]
    n = len(df)

    bar_in_week = ind["bar_in_week"]
    prev_week_return = ind["prev_week_return"]
    atr = ind["atr24"]

    # Condicion base de entrada: barra de reapertura correcta y semana previa
    # (ya cerrada) suficientemente debil.
    entry_condition = (bar_in_week == offset_barras) & (prev_week_return < -umbral_debilidad)
    entry_condition = entry_condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    cond_vals = entry_condition.values

    in_position = False
    entry_price = 0.0
    stop_price = -np.inf
    bars_since_entry = 0
    entry_idx_pos = -1

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx_pos
            hit_stop = close_vals[i] < stop_price
            hit_time = bars_since_entry >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False

        if not in_position and cond_vals[i] and not np.isnan(atr_vals[i]):
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            stop_price = entry_price - stop_atr * atr_vals[i]
            entry_idx_pos = i

    return entries, exits