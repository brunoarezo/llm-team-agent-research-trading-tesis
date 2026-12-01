import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_filtro": (0.0, 3.0, "float"),
}


def _compute(df, vol_n, k_filtro):
    close = df["close"]

    # Hora de cada barra según el índice (solo metadato de calendario, no precio).
    hours = pd.Series(df.index.hour, index=df.index)

    # Descubrimiento causal de la hora de cierre de sesión: el máximo de horas
    # observadas hasta (e incluyendo) la barra actual. No mira nada posterior:
    # en cada instante solo usa horas ya vistas. Tras la primera vuelta de la
    # rejilla horaria (fija) se estabiliza y marca siempre la misma hora.
    running_max_hour = hours.expanding().max()
    is_last_bar_of_day = (hours == running_max_hour)

    # Retorno de cada barra de 4h respecto a la barra anterior (causal).
    bar_return = close.pct_change()

    # Sub-serie de cierres correspondientes a la última barra de cada día.
    eod_close = close.where(is_last_bar_of_day).dropna()
    eod_return = eod_close.pct_change()

    # Volatilidad de los vol_n retornos de cierre-de-día YA CERRADOS: se
    # excluye el retorno del día actual con shift(1) antes de la ventana.
    eod_return_prev = eod_return.shift(1)
    eod_vol = eod_return_prev.rolling(vol_n, min_periods=vol_n).std()

    # Se propagan (solo hacia adelante, ffill) los valores diarios a la
    # rejilla completa de 4h para poder alinearlos con df.index.
    day_return_full = eod_return.reindex(df.index).ffill()
    eod_vol_full = eod_vol.reindex(df.index).ffill()

    threshold = -k_filtro * eod_vol_full

    return is_last_bar_of_day, bar_return, day_return_full, eod_vol_full, threshold


def indicators(df, vol_n, k_filtro):
    is_last_bar_of_day, bar_return, day_return_full, eod_vol_full, threshold = _compute(
        df, vol_n, k_filtro
    )
    out = pd.DataFrame(index=df.index)
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["bar_return"] = bar_return
    out["day_return"] = day_return_full
    out["eod_vol"] = eod_vol_full
    out["threshold"] = threshold
    return out


def generate_signals(df, vol_n, k_filtro):
    is_last_bar_of_day, bar_return, day_return_full, eod_vol_full, threshold = _compute(
        df, vol_n, k_filtro
    )

    vol_ready = eod_vol_full.notna()
    not_extreme_bearish = bar_return >= threshold

    entries = is_last_bar_of_day & vol_ready & not_extreme_bearish
    # Salida: cierre de la primera barra del día siguiente (hold_bars = 1).
    exits = is_last_bar_of_day.shift(1)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits