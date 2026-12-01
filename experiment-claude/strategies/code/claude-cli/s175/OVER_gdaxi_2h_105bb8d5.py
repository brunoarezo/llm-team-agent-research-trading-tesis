import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_arrastre": (0.0, 0.02, "float"),   # retorno acumulado intradia minimo (fraccion, p.ej. 0.005 = 0.5%)
    "n_vol": (5, 40, "int"),                   # ventana en barras 2h para la volatilidad realizada
    "ventana_pct": (50, 300, "int"),           # ventana rolling (en barras) para el percentil historico de volatilidad
    "pct_vol": (0.1, 0.9, "float"),            # percentil de volatilidad por debajo del cual se permite entrar
}


def _session_marks(df):
    """Identifica causalmente la primera y la ultima barra 2h de cada sesion
    usando solo la hora de la propia barra y el maximo/minimo de hora visto
    hasta el momento (expanding), sin mirar filas futuras."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx).astype(float)

    running_max_hour = hour.expanding(min_periods=1).max()
    running_min_hour = hour.expanding(min_periods=1).min()

    is_last_bar_of_day = (hour == running_max_hour)
    is_first_bar_of_day = (hour == running_min_hour)
    return hour, running_max_hour, running_min_hour, is_first_bar_of_day, is_last_bar_of_day


def indicators(df, umbral_arrastre, n_vol, ventana_pct, pct_vol):
    close = df["close"]
    open_ = df["open"]

    day_key = pd.Series(df.index.date, index=df.index)
    # transform('first') solo usa la barra mas temprana del dia (siempre anterior
    # o igual a la barra actual), no incorpora informacion futura.
    day_open = open_.groupby(day_key).transform("first")
    cum_return_intraday = close / day_open - 1.0

    ret = close.pct_change()
    realized_vol = ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_threshold = realized_vol.rolling(window=ventana_pct, min_periods=ventana_pct).quantile(pct_vol)

    _, _, _, is_first_bar_of_day, is_last_bar_of_day = _session_marks(df)

    out = pd.DataFrame(index=df.index)
    out["cum_return_intraday"] = cum_return_intraday
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    return out


def generate_signals(df, umbral_arrastre, n_vol, ventana_pct, pct_vol):
    ind = indicators(df, umbral_arrastre, n_vol, ventana_pct, pct_vol)

    cond_arrastre = ind["cum_return_intraday"] > umbral_arrastre
    cond_vol = ind["realized_vol"] < ind["vol_threshold"]
    cond_ultima_barra = ind["is_last_bar_of_day"] == 1.0

    entries = cond_ultima_barra & cond_arrastre & cond_vol
    exits = ind["is_first_bar_of_day"] == 1.0

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits