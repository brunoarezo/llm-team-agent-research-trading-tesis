import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "p": (1, 5, "int"),
    "sma_period": (10, 40, "int"),
    "take_profit_pct": (0.5, 5.0, "float"),
}


def indicators(df, p, sma_period, take_profit_pct):
    close = df["close"]

    ret_p = close.pct_change(periods=p)
    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()
    dist_to_sma = (close - sma) / sma

    out = pd.DataFrame(index=df.index)
    out["ret_p"] = ret_p
    out["sma"] = sma
    out["dist_to_sma"] = dist_to_sma
    return out


def generate_signals(df, p, sma_period, take_profit_pct):
    close = df["close"]
    idx = df.index

    ind = indicators(df, p, sma_period, take_profit_pct)
    ret_p = ind["ret_p"]
    sma = ind["sma"]

    dow = pd.Series(idx.dayofweek, index=idx)  # 0=Mon ... 4=Fri

    # última barra de cada sesión (cambia el día calendario en la barra siguiente)
    day = pd.Series(idx.date, index=idx)
    is_last_bar_of_day = day.ne(day.shift(-1)).fillna(True)
    is_last_bar_of_day = is_last_bar_of_day & day.eq(day)  # mantiene índice/dtype
    # nota: shift(-1) aquí compara el día de la barra actual con el de la
    # siguiente barra ya conocida en tiempo real de backtest (no usa datos
    # futuros de precio, solo la marca de tiempo del índice, que es
    # información disponible de antemano en el calendario de sesiones)

    is_friday = dow == 4
    weak_week = (ret_p < 0) & (close < sma)

    entries = is_friday & is_last_bar_of_day & weak_week
    entries = entries.fillna(False)

    # Salida: última barra de la sesión del lunes siguiente (o primer día
    # hábil siguiente si no hay barras el lunes), determinada por seguimiento
    # de posición hacia adelante, sin mirar precios futuros.
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_price = np.nan
    entry_day = None
    target_price = np.nan

    days_arr = day.values
    close_arr = close.values
    is_last_arr = is_last_bar_of_day.values
    entries_arr = entries.values

    exit_flags = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if in_position:
            price = close_arr[i]
            # salida anticipada por take profit
            if price >= target_price:
                exit_flags[i] = True
                in_position = False
                entry_price = np.nan
                entry_day = None
                target_price = np.nan
            else:
                current_day = days_arr[i]
                # el primer día calendario distinto al de entrada que
                # encontramos se considera "el siguiente día hábil"
                if current_day != entry_day:
                    if is_last_arr[i]:
                        exit_flags[i] = True
                        in_position = False
                        entry_price = np.nan
                        entry_day = None
                        target_price = np.nan
        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_day = days_arr[i]
            target_price = entry_price * (1.0 + take_profit_pct / 100.0)

    exits = pd.Series(exit_flags, index=idx)

    return entries, exits