import pandas as pd
import numpy as np

PARAM_SPACE = {
    "H": (5, 40, "int"),
    "p_entry": (0.05, 0.35, "float"),
    "dist_window_days": (30, 90, "int"),
    "days_before_month_end": (2, 5, "int"),
    "days_after_month_start": (1, 4, "int"),
}


def _calendar_window_masks(index, days_before_month_end, days_after_month_start):
    """
    Calcula, para cada barra, si su fecha cae dentro de la ventana de
    calendario de fin/inicio de mes. Usa exclusivamente aritmética de
    calendario (mes/día de la semana de la fecha de la barra actual),
    nunca precios ni fechas futuras: por lo tanto no introduce look-ahead.
    """
    dates = index.normalize()
    periods = dates.to_period("M")
    month_start = periods.to_timestamp(how="start")
    month_end = periods.to_timestamp(how="end").normalize()

    d64 = dates.values.astype("datetime64[D]")
    ms64 = month_start.values.astype("datetime64[D]")
    me64 = month_end.values.astype("datetime64[D]")

    # dias habiles transcurridos desde el inicio del mes hasta la barra (inclusive)
    elapsed = np.busday_count(ms64, d64 + np.timedelta64(1, "D"))
    # dias habiles restantes hasta el fin de mes desde la barra (inclusive)
    remaining = np.busday_count(d64, me64 + np.timedelta64(1, "D"))

    in_end_window = remaining <= days_before_month_end
    in_start_window = elapsed <= days_after_month_start
    in_window = in_end_window | in_start_window

    return (
        pd.Series(in_window, index=index),
        pd.Series(in_start_window, index=index),
    )


def indicators(df, H, p_entry, dist_window_days, days_before_month_end, days_after_month_start):
    close = df["close"]

    # retorno acumulado de las ultimas H barras (usa solo close actual y close de H barras atras)
    ret_H = close.pct_change(periods=H)

    # media movil de H barras, usada como referencia de salida
    sma_H = close.rolling(window=H, min_periods=H).mean()

    # distribucion trailing (solo pasado + barra actual) de retornos de H barras
    dist_window_bars = max(int(dist_window_days * 24), H * 5)
    min_p = max(H * 5, 50)
    lower_q = ret_H.rolling(window=dist_window_bars, min_periods=min_p).quantile(p_entry)

    in_window, in_start_window = _calendar_window_masks(
        df.index, days_before_month_end, days_after_month_start
    )

    out = pd.DataFrame(index=df.index)
    out["ret_H"] = ret_H
    out["sma_H"] = sma_H
    out["lower_q"] = lower_q
    out["in_window"] = in_window.astype(float)
    out["in_start_window"] = in_start_window.astype(float)
    return out


def generate_signals(df, H, p_entry, dist_window_days, days_before_month_end, days_after_month_start):
    ind = indicators(df, H, p_entry, dist_window_days, days_before_month_end, days_after_month_start)

    close = df["close"].values
    ret_H = ind["ret_H"].values
    lower_q = ind["lower_q"].values
    sma_H = ind["sma_H"].values
    in_window = ind["in_window"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_entry = ~np.isnan(ret_H) & ~np.isnan(lower_q)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if in_position:
            cum_ret_since_entry = (close[i] / entry_price) - 1.0

            take_profit_exit = False
            if not np.isnan(sma_H[i]):
                take_profit_exit = (cum_ret_since_entry > 0.0) and (close[i] > sma_H[i])

            window_ended = not in_window[i]

            if take_profit_exit or window_ended:
                exits[i] = True
                in_position = False
                entry_price = np.nan
            continue

        if valid_entry[i] and in_window[i] and ret_H[i] < lower_q[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)