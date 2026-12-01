import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_vol": (0.3, 2.5, "float"),
    "n_vol": (10, 60, "int"),
    "hora_entrada": (8, 11, "int"),
    "hora_salida": (12, 22, "int"),
}


def _asian_session_stats(df, hour):
    """
    Calcula, para cada barra, el open de la primera barra asiática (00:00-06:00
    hora del dato) y el close de la última barra asiática DEL MISMO DIA, pero
    solo los revela (deja de ser NaN) a partir de la barra en que la sesión
    asiática ya está cerrada (hour >= 6). Antes de esa hora el valor es NaN,
    de modo que ninguna barra "ve" el resultado de una sesión que todavía no
    ha terminado.
    """
    day = pd.Series(df.index.normalize(), index=df.index)
    is_asia = hour < 6

    asia_open_by_day = df.loc[is_asia, "open"].groupby(day[is_asia]).first()
    asia_close_by_day = df.loc[is_asia, "close"].groupby(day[is_asia]).last()

    asia_open_full = day.map(asia_open_by_day)
    asia_close_full = day.map(asia_close_by_day)

    # No revelar el resultado de la sesión asiática hasta que esta ha cerrado
    # (hour >= 6) para la barra que se está evaluando.
    available = hour >= 6
    asia_open_full = asia_open_full.where(available)
    asia_close_full = asia_close_full.where(available)

    return asia_open_full, asia_close_full


def indicators(df, k_vol, n_vol, hora_entrada, hora_salida):
    hour = df.index.hour
    dow = df.index.dayofweek

    asia_open, asia_close = _asian_session_stats(df, hour)
    ret_asia = asia_close / asia_open - 1.0

    # Volatilidad reciente de los retornos horarios, calculada SOLO con
    # barras estrictamente anteriores a la actual (shift(1) antes del
    # rolling), para escalar el umbral de desplazamiento asiático exigido.
    ret_1h = df["close"].pct_change()
    vol_n = ret_1h.shift(1).rolling(n_vol, min_periods=n_vol).std()
    threshold = -k_vol * vol_n

    gap_to_target = asia_open - df["close"]  # positivo si aun no se alcanza el objetivo

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["dow"] = dow
    out["asia_open"] = asia_open
    out["asia_close"] = asia_close
    out["ret_asia"] = ret_asia
    out["vol_n"] = vol_n
    out["threshold"] = threshold
    out["gap_to_target"] = gap_to_target
    return out


def generate_signals(df, k_vol, n_vol, hora_entrada, hora_salida):
    ind = indicators(df, k_vol, n_vol, hora_entrada, hora_salida)

    hour = ind["hour"]
    dow = ind["dow"]
    ret_asia = ind["ret_asia"]
    threshold = ind["threshold"]
    asia_open = ind["asia_open"]
    asia_close = ind["asia_close"]

    valid = ret_asia.notna() & threshold.notna() & asia_open.notna() & asia_close.notna()

    entries = (
        (dow <= 1)  # lunes (0) o martes (1)
        & (hour == hora_entrada)
        & (ret_asia < threshold)
        & (df["close"] < asia_close)
        & valid
    )

    # Salida: al llegar (o pasar) la hora de salida del mismo día -cubre el
    # caso de que no exista barra exactamente en hora_salida, usando la
    # primera barra disponible a partir de esa hora-, o antes si el precio
    # alcanza el open de la primera barra asiática del día (objetivo de
    # reversión a la media).
    hit_target = df["close"] >= asia_open
    hit_target = hit_target & asia_open.notna()

    exits = (hour >= hora_salida) | hit_target

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits