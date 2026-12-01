import numpy as np
import pandas as pd

PARAM_SPACE = {
    "theta": (0.01, 0.6, "float"),
}

_EU_HOURS = (10, 12, 14)
_US_HOURS = (16, 18, 20)
_SIGMA_WINDOW = 120
_HOLD_MIN = 8
_HOLD_MAX = 14


def _hour_array(df):
    return np.asarray(df.index.hour)


def _date_array(df):
    # fecha de calendario de cada barra (sirve solo para agrupar el bloque
    # europeo dentro de la misma jornada de broker)
    return np.asarray(df.index.date)


def indicators(df, theta):
    close = df["close"]
    high = df["high"]

    hour = _hour_array(df)
    date = _date_array(df)

    is_eu = np.isin(hour, _EU_HOURS)

    # Maximo acumulado de los high del bloque europeo (10,12,14), reiniciado
    # cada jornada de broker. Usamos -inf en las barras que no son del bloque
    # europeo para que el cummax no las tenga en cuenta, y luego recuperamos
    # NaN donde todavia no hubo ninguna barra europea ese dia.
    masked_high = np.where(is_eu, high.to_numpy(dtype=float), -np.inf)
    masked_high = pd.Series(masked_high, index=df.index)
    date_series = pd.Series(date, index=df.index)
    cummax_eu = masked_high.groupby(date_series).cummax()
    nivel_eu = cummax_eu.replace(-np.inf, np.nan)

    # Sigma fija: ventana FIJA de 120 barras, rezagada una barra, independiente
    # de theta y del eje de entrada/salida.
    log_ret = np.log(close / close.shift(1))
    sigma_fija = log_ret.rolling(_SIGMA_WINDOW).std().shift(1)

    threshold = nivel_eu * (1.0 + theta * sigma_fija)

    out = pd.DataFrame(
        {
            "nivel_eu": nivel_eu,
            "sigma_fija": sigma_fija,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, theta):
    ind = indicators(df, theta)
    nivel_eu = ind["nivel_eu"].to_numpy()
    threshold = ind["threshold"].to_numpy()

    close = df["close"].to_numpy(dtype=float)
    hour = _hour_array(df)
    date = _date_array(df)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_i = -1
    entry_level = np.nan
    last_entry_date = None

    for i in range(n):
        h = hour[i]
        is_us_bar = h in _US_HOURS

        if not position_open:
            if is_us_bar:
                lvl = nivel_eu[i]
                thr = threshold[i]
                if not np.isnan(lvl) and not np.isnan(thr):
                    cur_date = date[i]
                    if close[i] > thr and last_entry_date != cur_date:
                        entries[i] = True
                        position_open = True
                        entry_i = i
                        entry_level = lvl
                        last_entry_date = cur_date
        else:
            if is_us_bar:
                bars_held = i - entry_i
                # Salida anticipada: el techo europeo conquistado se perdio.
                if close[i] < entry_level:
                    exits[i] = True
                    position_open = False
                elif bars_held >= _HOLD_MAX:
                    exits[i] = True
                    position_open = False
                elif bars_held >= _HOLD_MIN:
                    exits[i] = True
                    position_open = False
                # si no se cumple ninguna condicion, se sigue en la barra
                # siguiente con hora en {16,18,20}

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s