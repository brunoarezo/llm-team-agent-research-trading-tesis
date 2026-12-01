import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_max_pct": (0.005, 0.05, "float"),
    "pct_extremo": (0.0, 0.4, "float"),
    "closing_hour": (12, 16, "int"),
}


def indicators(df, atr_n, vol_max_pct, pct_extremo, closing_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado solo con barras estrictamente anteriores a la actual:
    # se toma el promedio de TR de las 'atr_n' barras previas, excluyendo
    # la barra en curso.
    atr_prev = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()
    vol_ratio = atr_prev / prev_close

    # Posición del cierre dentro del rango de la propia barra (dato ya
    # cerrado al momento de evaluar la barra actual, no es información futura).
    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    # Hora de la barra: permite identificar, sin mirar al futuro, si la barra
    # corresponde al último tramo horario de la sesión regular (la barra cuyo
    # cierre coincide con el cierre de sesión) o al primer tramo del día
    # siguiente. Se deriva únicamente del propio índice de la barra actual.
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_prev": atr_prev,
            "vol_ratio": vol_ratio,
            "close_position": close_position,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_max_pct, pct_extremo, closing_hour):
    ind = indicators(df, atr_n, vol_max_pct, pct_extremo, closing_hour)

    es_ultima_barra_dia = ind["hour"] == closing_hour

    filtro_vol = ind["vol_ratio"] < vol_max_pct

    filtro_extremo = ind["close_position"] >= pct_extremo

    entries = (es_ultima_barra_dia & filtro_vol & filtro_extremo).fillna(False)

    # Salida incondicional en la barra inmediatamente siguiente a la entrada
    # (la primera barra con datos de la sesión siguiente, que es la próxima
    # fila disponible tras el gap). Usar shift(1) de las entradas solo mira
    # hacia atrás: en la barra t se cierra lo abierto en t-1, sin usar ningún
    # dato de t en adelante.
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits