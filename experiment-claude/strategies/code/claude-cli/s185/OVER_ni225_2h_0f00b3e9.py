import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_por_sesion": (2, 6, "int"),
    "atr_n": (5, 30, "int"),
    "k_max": (0.5, 4.0, "float"),
}


def _session_frame(df, barras_por_sesion):
    """Calcula, sin usar información futura, la posición de cada barra
    dentro de su día de sesión y la apertura de ese día.

    bar_in_day usa groupby().cumcount(): en la barra t solo cuenta cuántas
    barras del mismo día ya se han visto hasta t (pasado/presente), nunca
    barras posteriores. day_open toma el "first" del grupo: para cualquier
    barra del día, la primera barra de ese mismo día ya ocurrió antes (los
    índices están ordenados cronológicamente), así que no hay fuga de
    información futura.
    """
    date_key = pd.Series(df.index.date, index=df.index)

    bar_in_day = df.groupby(date_key).cumcount()
    day_open = df.groupby(date_key)["open"].transform("first")

    is_first_bar = bar_in_day == 0
    is_last_bar = bar_in_day == (barras_por_sesion - 1)

    return bar_in_day, day_open, is_first_bar, is_last_bar


def indicators(df, barras_por_sesion, atr_n, k_max):
    bar_in_day, day_open, is_first_bar, is_last_bar = _session_frame(
        df, barras_por_sesion
    )

    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = np.maximum(
        (high - low).to_numpy(),
        np.maximum(
            (high - prev_close).abs().to_numpy(),
            (low - prev_close).abs().to_numpy(),
        ),
    )
    tr = pd.Series(tr, index=df.index)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / prev_close

    # Retorno de la sesión japonesa en curso, acumulado hasta la barra
    # actual (barra cerrada): en la última barra del día coincide con el
    # retorno de la sesión completa.
    ret_sesion = close / day_open - 1.0

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["bar_in_day"] = bar_in_day.astype(float)
    out["ret_sesion"] = ret_sesion
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["umbral_sobreextension"] = k_max * atr_pct
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, barras_por_sesion, atr_n, k_max):
    ind = indicators(df, barras_por_sesion, atr_n, k_max)

    is_first_bar = ind["is_first_bar"] == 1.0
    is_last_bar = ind["is_last_bar"] == 1.0

    ret_sesion = ind["ret_sesion"]
    umbral = ind["umbral_sobreextension"]

    # Prima overnight: la sesión japonesa cerró en positivo (flujo no fue
    # venta forzada) pero sin sobreextenderse más allá de k_max * ATR%,
    # evitando comprar el cierre de un día ya eufórico.
    condicion_prima = (ret_sesion > 0) & (ret_sesion < umbral)

    entries = (is_last_bar & condicion_prima).fillna(False).astype(bool)

    # Salida fija: primera barra de la reapertura de la siguiente sesión
    # japonesa (tenencia de una noche por construcción del timeframe).
    exits = is_first_bar.fillna(False).astype(bool)

    return entries, exits