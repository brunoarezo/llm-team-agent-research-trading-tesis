import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 8, "int"),
    "take_atr": (0.5, 4.0, "float"),
}


def indicators(df, umbral_ret, atr_n, hold_bars, take_atr):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    weekday = df.index.weekday
    is_monday = pd.Series(weekday == 0, index=df.index)

    # Proxy causal de "última barra del día": máximo acumulado (solo pasado
    # + barra actual) del minuto del día. Cuando la barra actual coincide
    # con ese máximo, es la barra más tardía observada hasta el momento en
    # el ciclo horario, lo que identifica el cierre de sesión sin mirar
    # nunca hacia adelante.
    minute_of_day = pd.Series(
        df.index.hour * 60 + df.index.minute, index=df.index
    )
    running_max_minute = minute_of_day.expanding().max()
    is_last_bar_of_day = minute_of_day == running_max_minute

    # Primer cierre de cada día natural: broadcast causal del primer valor
    # observado ese día (siempre ocurrido antes o igual a la barra actual).
    day_key = pd.Series(df.index.normalize(), index=df.index)
    first_close_of_day = close.groupby(day_key).transform("first")

    atr_safe = atr.replace(0.0, np.nan)
    monday_ret_atr = (close - first_close_of_day) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_monday"] = is_monday
    out["is_last_bar_of_day"] = is_last_bar_of_day
    out["first_close_of_day"] = first_close_of_day
    out["monday_ret_atr"] = monday_ret_atr
    return out


def generate_signals(df, umbral_ret, atr_n, hold_bars, take_atr):
    ind = indicators(df, umbral_ret, atr_n, hold_bars, take_atr)
    close = df["close"]
    high = df["high"]
    atr = ind["atr"]
    n = len(df)

    entry_cond = (
        ind["is_monday"]
        & ind["is_last_bar_of_day"]
        & atr.notna()
        & (ind["monday_ret_atr"] < -umbral_ret)
    )
    entry_positions = set(np.flatnonzero(entry_cond.to_numpy()).tolist())

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            take_profit_hit = high_vals[i] >= entry_price + take_atr * entry_atr
            time_hit = bars_in_trade >= hold_bars
            if take_profit_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
        elif i in entry_positions:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr.iloc[i]
            bars_in_trade = 0

    return entries, exits