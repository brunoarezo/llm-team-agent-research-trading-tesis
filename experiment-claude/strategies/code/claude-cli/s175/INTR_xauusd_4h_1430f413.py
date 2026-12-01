import pandas as pd

PARAM_SPACE = {
    "hora_apertura_ue": (6, 10, "int"),     # hora (UTC) de la barra 4h que contiene el arranque europeo
    "dia_inicio": (0, 4, "int"),            # límite inferior del rango de días activos (0=lunes ... 4=viernes)
    "dia_fin": (0, 4, "int"),               # límite superior del rango de días activos
    "umbral_ret": (-0.01, 0.01, "float"),   # umbral sobre el retorno de la barra 4h anterior ya cerrada
    "hold_barras": (1, 6, "int"),           # nº de barras 4h que se mantiene la posición (salida por tiempo)
}


def indicators(df, hora_apertura_ue, dia_inicio, dia_fin, umbral_ret, hold_barras):
    # Valores continuos/intermedios: retorno de la barra actual y de la anterior (cerrada),
    # más la hora y el día de la semana de cada barra, derivados solo del índice y de close.
    ret = df["close"].pct_change()
    ret_prev = ret.shift(1)
    hour = pd.Series(df.index.hour, index=df.index, dtype="float64")
    weekday = pd.Series(df.index.dayofweek, index=df.index, dtype="float64")

    out = pd.DataFrame(
        {
            "ret": ret,
            "ret_prev": ret_prev,
            "hour": hour,
            "weekday": weekday,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura_ue, dia_inicio, dia_fin, umbral_ret, hold_barras):
    ind = indicators(df, hora_apertura_ue, dia_inicio, dia_fin, umbral_ret, hold_barras)

    dia_lo = min(dia_inicio, dia_fin)
    dia_hi = max(dia_inicio, dia_fin)

    es_hora_apertura_ue = ind["hour"] == hora_apertura_ue
    es_dia_activo = (ind["weekday"] >= dia_lo) & (ind["weekday"] <= dia_hi)

    # Retorno de la barra 4h inmediatamente anterior (ya cerrada, sin usar la barra actual).
    ret_prev = ind["ret_prev"]
    momentum_debil = ret_prev < umbral_ret  # NaN (primera barra) evalúa a False

    entries = (es_hora_apertura_ue & es_dia_activo & momentum_debil).fillna(False).astype(bool)

    # Salida por tiempo: se cierra exactamente 'hold_barras' barras después de cada entrada.
    exits = entries.shift(hold_barras).fillna(False).astype(bool)

    return entries, exits