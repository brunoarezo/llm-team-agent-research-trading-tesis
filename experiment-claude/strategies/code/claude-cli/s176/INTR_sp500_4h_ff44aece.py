import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 150, "int"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (4, 40, "int"),
    "take_atr": (0.5, 6.0, "float"),
}


def _weekly_prev_return(df):
    """
    Para cada barra, devuelve el retorno cierre-a-cierre de la SEMANA ANTERIOR
    ya completada (constante durante toda la semana en curso) y un booleano
    que marca la primera barra de cada semana. No usa información futura:
    el retorno de la semana k-1 solo depende de cierres anteriores a la
    semana k.
    """
    close = df["close"]

    # Identificador ISO año-semana, ordena cronológicamente como string.
    week_id = pd.Series(df.index.strftime("%G-%V"), index=df.index)

    is_new_week = (week_id != week_id.shift(1)).fillna(True)

    # Cierre de cada semana (último dato observado dentro de esa semana).
    weekly_close = df.groupby(week_id)["close"].last()

    # Retorno de la semana k respecto a la semana k-1 (cierre a cierre).
    weekly_return = weekly_close.pct_change()

    # Para las barras de la semana k queremos el retorno de la semana k-1,
    # que ya está totalmente materializado antes de que empiece la semana k.
    prev_week_return_by_week = weekly_return.shift(1)

    prev_week_return = week_id.map(prev_week_return_by_week)
    prev_week_return.index = df.index

    return prev_week_return, is_new_week


def indicators(df, n_trend, n_atr, hold_bars, take_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    prev_week_return, is_new_week = _weekly_prev_return(df)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "prev_week_return": prev_week_return,
            "is_new_week": is_new_week.astype(int),
        },
        index=df.index,
    )
    # hold_bars y take_atr no generan una serie continua propia (son
    # parámetros de gestión de la salida), se usan directamente en
    # generate_signals junto con atr y el precio de entrada.
    return out


def generate_signals(df, n_trend, n_atr, hold_bars, take_atr):
    close = df["close"]
    ind = indicators(df, n_trend, n_atr, hold_bars, take_atr)

    sma_trend = ind["sma_trend"]
    atr = ind["atr"]
    prev_week_return = ind["prev_week_return"]
    is_new_week = ind["is_new_week"].astype(bool)

    entry_condition = (
        is_new_week
        & (prev_week_return < 0)
        & (close > sma_trend)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    in_position = False
    entry_price = np.nan
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_i = i
        else:
            bars_held = i - entry_i
            atr_now = atr_vals[i]

            take_profit_hit = False
            if not np.isnan(atr_now) and entry_price != 0:
                current_return = (close_vals[i] - entry_price) / entry_price
                take_profit_hit = current_return > (take_atr * atr_now / entry_price)

            horizon_hit = bars_held >= hold_bars

            if horizon_hit or take_profit_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_i = -1

    return entries, exits