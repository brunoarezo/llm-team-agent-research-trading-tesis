import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (-0.03, 0.03, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (5, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _week_end_close_causal(close, is_monday_first_bar):
    # Cierre de la ultima barra de negociacion anterior a cada "primera barra
    # del lunes" (viernes u ultimo dia habil de la semana previa). Se usa
    # exclusivamente shift(1) sobre el propio cierre, es decir el valor de la
    # barra inmediatamente anterior, ya cerrada: no hay informacion futura.
    week_end = pd.Series(np.nan, index=close.index)
    prior_close = close.shift(1)
    week_end[is_monday_first_bar] = prior_close[is_monday_first_bar]
    return week_end


def indicators(df, ret_max, ma_n, hold_bars, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    weekday = pd.Series(idx.weekday, index=idx)
    date_vals = pd.Series(idx.date, index=idx)
    is_new_day = date_vals.ne(date_vals.shift(1))
    is_monday_first_bar = is_new_day & (weekday == 0)

    week_end_close = _week_end_close_causal(close, is_monday_first_bar)

    # Subserie que contiene, solo en cada "primera barra del lunes", el cierre
    # del viernes que acaba de terminar. shift(1) aplicado a esta subserie
    # (ordenada cronologicamente igual que el indice original) entrega, sin
    # mirar nunca hacia adelante, el cierre del viernes de la semana anterior
    # a ese, ya que ambos valores provienen de barras pasadas ya materializadas.
    monday_positions = week_end_close[is_monday_first_bar]
    prev_friday_of_friday = monday_positions.shift(1)

    prev_week_return = pd.Series(np.nan, index=idx)
    prev_week_return[is_monday_first_bar] = (
        monday_positions / prev_friday_of_friday - 1.0
    ).values

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(
        {
            "is_monday_first_bar": is_monday_first_bar.astype(float),
            "prev_week_return": prev_week_return,
            "ma": ma,
            "atr": atr,
            "week_end_close": week_end_close,
        },
        index=idx,
    )
    return out


def generate_signals(df, ret_max, ma_n, hold_bars, stop_atr, atr_n):
    ind = indicators(df, ret_max, ma_n, hold_bars, stop_atr, atr_n)
    close = df["close"]
    low = df["low"]

    is_monday_first_bar = ind["is_monday_first_bar"] > 0.5
    prev_week_return = ind["prev_week_return"]
    ma = ind["ma"]
    atr = ind["atr"]

    trend_ok = close > ma
    pullback_ok = prev_week_return.notna() & (prev_week_return < ret_max)

    entries = (is_monday_first_bar & trend_ok & pullback_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    entries_vals = entries.values

    in_position = False
    bars_in_trade = 0
    entry_low_ref = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if not np.isnan(atr_vals[i]):
                stop_level = entry_low_ref - stop_atr * atr_vals[i]
            else:
                stop_level = -np.inf
            time_exit = bars_in_trade >= hold_bars
            stop_exit = close_vals[i] < stop_level
            if time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_low_ref = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_in_trade = 0
            entry_low_ref = low_vals[i]

    return entries, exits