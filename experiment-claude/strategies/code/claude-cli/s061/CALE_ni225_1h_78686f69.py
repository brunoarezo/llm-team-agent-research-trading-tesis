import pandas as pd


PARAM_SPACE = {
    "hora_entrada": (7, 11, "int"),   # hora (0-23) de la barra de apertura de Tokio el martes
    "hora_salida": (13, 17, "int"),   # hora (0-23) de cierre de Tokio; se sale en la barra anterior, el miércoles
}


def indicators(df, hora_entrada, hora_salida):
    # Valores continuos derivados exclusivamente del timestamp de cada barra
    # (día de la semana, hora) y de su distancia a los cortes horarios
    # declarados por los parámetros. No usan datos futuros: cada fila solo
    # depende de su propio índice.
    hour = df.index.hour.astype(float)
    dow = df.index.dayofweek.astype(float)  # lunes=0 ... domingo=6

    hora_cierre_efectiva = hora_salida - 1  # última barra regular antes del cierre de Tokio

    dist_entrada_horas = hour - float(hora_entrada)
    dist_salida_horas = hour - float(hora_cierre_efectiva)

    out = pd.DataFrame(
        {
            "hour": hour,
            "dayofweek": dow,
            "dist_entrada_horas": dist_entrada_horas,
            "dist_salida_horas": dist_salida_horas,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida):
    hour = df.index.hour
    dow = df.index.dayofweek  # lunes=0, martes=1, miércoles=2

    hora_cierre_efectiva = hora_salida - 1

    # Entrada: primera (y única, en datos horarios) barra del martes cuya
    # hora coincide con la apertura de la sesión de Tokio.
    entries = pd.Series((dow == 1) & (hour == hora_entrada), index=df.index)

    # Salida: barra del miércoles inmediatamente anterior a la hora de
    # cierre de Tokio (hold fijo por calendario, ancla horaria explícita).
    exits = pd.Series((dow == 2) & (hour == hora_cierre_efectiva), index=df.index)

    return entries, exits