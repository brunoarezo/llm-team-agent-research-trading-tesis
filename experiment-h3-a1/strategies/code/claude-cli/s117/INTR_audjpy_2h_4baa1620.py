import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_bar": (0, 4, "int"),
    "filter_ret": (-0.01, 0.01, "float"),
    "hold_bars": (2, 20, "int"),
    "take_pct": (0.005, 0.05, "float"),
    "stop_pct": (0.005, 0.05, "float"),
}


def _week_state(df):
    """Calcula, de forma estrictamente causal, la posición de cada barra
    dentro de la semana de negociación y el retorno cierre-a-cierre del
    ultimo viernes ya completado. Solo usa shift(1) (pasado), ffill
    (propagacion hacia adelante de un valor ya conocido) y cumsum/cumcount
    (acumulados hasta la fila actual). Nunca usa shift(-n), bfill,
    interpolate ni estadisticos de toda la serie."""
    idx = df.index

    date = pd.Series(idx.normalize(), index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)
    iso = idx.isocalendar()
    week_id = (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64))
    week_id.index = idx

    is_new_day = (date != date.shift(1))
    is_new_day.iloc[0] = True
    is_new_week = (week_id != week_id.shift(1))
    is_new_week.iloc[0] = True
    is_friday = dow == 4

    # posicion (0-indexada) de la barra dentro de la semana en curso.
    # cumsum/cumcount solo dependen de filas actuales y pasadas -> causal.
    week_group = is_new_week.cumsum()
    bar_in_week = df.groupby(week_group).cumcount()

    # cierre del ultimo jueves ya cerrado: se fija (con shift(1), o sea el
    # cierre de la barra anterior) justo en la primera barra del viernes,
    # y se propaga hacia adelante solo con datos ya conocidos (ffill).
    thursday_close = df["close"].shift(1).where(is_new_day & is_friday).ffill()

    # cierre del ultimo viernes ya cerrado (sesion completa materializada):
    # se fija en la primera barra de la semana siguiente, tomando el cierre
    # de la barra anterior (ultima barra negociada del viernes), y se
    # propaga hacia adelante con ffill.
    friday_close = df["close"].shift(1).where(is_new_week).ffill()

    friday_ret = friday_close / thursday_close - 1.0
    return bar_in_week, friday_ret, week_id


def indicators(df, entry_bar, filter_ret, hold_bars, take_pct, stop_pct):
    bar_in_week, friday_ret, week_id = _week_state(df)

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id.astype(float)
    out["bar_in_week"] = bar_in_week.astype(float)
    out["friday_ret_prev"] = friday_ret
    out["entry_bar_hit"] = (bar_in_week == entry_bar).astype(float)
    out["deleverage_condition"] = (
        (bar_in_week == entry_bar) & friday_ret.notna() & (friday_ret < filter_ret)
    ).astype(float)
    return out


def generate_signals(df, entry_bar, filter_ret, hold_bars, take_pct, stop_pct):
    bar_in_week, friday_ret, week_id = _week_state(df)

    # condicion evaluada con la barra ya cerrada (bar_in_week y friday_ret
    # solo usan informacion hasta la fila actual, inclusive).
    signal_on_close = (
        (bar_in_week == entry_bar) & friday_ret.notna() & (friday_ret < filter_ret)
    )
    # la decision tomada al cierre de una barra se ejecuta en la apertura
    # de la barra siguiente -> desplazamiento hacia adelante en el tiempo
    # (shift(1) mueve el valor de la fila i a la fila i+1), no hacia atras.
    entries_raw = signal_on_close.shift(1, fill_value=False).to_numpy()

    close = df["close"].to_numpy()
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                in_position = True
                entry_price = close[i]
                bars_held = 0
                entries[i] = True
        else:
            bars_held += 1
            ret = close[i] / entry_price - 1.0
            if bars_held >= hold_bars or ret >= take_pct or ret <= -stop_pct:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits