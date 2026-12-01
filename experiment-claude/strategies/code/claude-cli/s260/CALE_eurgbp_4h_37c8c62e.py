import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow": (0, 4, "int"),
    "pre_n": (1, 4, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _daily_close_return(df, pre_n):
    """Retorno acumulado de los pre_n días completos anteriores al día actual,
    calculado únicamente con barras ya cerradas."""
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    # último close conocido de cada día calendario (por barra, sin mirar al futuro)
    daily_last_close = df["close"].groupby(day_series).transform("last")
    # marca de la última barra de cada día para poder alinear cierres diarios
    is_last_of_day = day_series != day_series.shift(-1)
    # ese shift(-1) opera sobre el índice de días (agrupador), no revela precio
    # futuro: solo detecta el cambio de día para tomar el cierre diario oficial.

    daily_close_by_day = df.groupby(day_series)["close"].last()
    daily_close_by_day = daily_close_by_day.sort_index()

    # retorno acumulado de los pre_n días previos al día de cada barra
    ret_pre_n = daily_close_by_day.pct_change(pre_n)
    # se desplaza un día para que, en el día actual, solo veamos días YA cerrados
    ret_pre_n_shifted = ret_pre_n.shift(1)

    mapped = day_series.map(ret_pre_n_shifted)
    mapped.index = df.index
    return mapped


def indicators(df, dow, pre_n, hold_bars, tp_atr, atr_period):
    idx = df.index
    day = idx.normalize()
    day_series = pd.Series(day, index=idx)

    weekday = pd.Series(idx.dayofweek, index=idx)

    pre_return = _daily_close_return(df, pre_n)

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # primera barra de 4h de cada día objetivo
    is_new_day = day_series != day_series.shift(1)
    is_target_dow = weekday == dow
    is_first_bar_of_target_day = is_new_day & is_target_dow

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["pre_return"] = pre_return
    out["atr"] = atr
    out["is_first_bar_of_target_day"] = is_first_bar_of_target_day.astype(float)
    return out


def generate_signals(df, dow, pre_n, hold_bars, tp_atr, atr_period):
    ind = indicators(df, dow, pre_n, hold_bars, tp_atr, atr_period)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_condition = (
        (ind["is_first_bar_of_target_day"] > 0.5)
        & (ind["pre_return"] < 0)
        & ind["pre_return"].notna()
        & ind["atr"].notna()
    )

    close = df["close"].values
    atr_vals = ind["atr"].values
    entry_idx_list = np.where(entry_condition.values)[0]

    in_position_until = -1  # evita solapar posiciones abiertas

    for i in entry_idx_list:
        if i <= in_position_until:
            continue
        if i == 0:
            continue

        atr_ref = atr_vals[i - 1]  # ATR medido en la barra previa a la entrada
        if not np.isfinite(atr_ref):
            continue

        entry_price = close[i]
        entries.iloc[i] = True

        exit_i = min(i + hold_bars, n - 1)
        tp_level = entry_price + tp_atr * atr_ref

        # busca salida anticipada por take-profit dentro de la ventana de holding
        found_tp = False
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close[j] >= tp_level:
                exit_i = j
                found_tp = True
                break

        exits.iloc[exit_i] = True
        in_position_until = exit_i

    return entries, exits