import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "dia_set": (1, 3, "int"),
    "hold_bars": (4, 48, "int"),
    "umbral_ret": (-0.01, 0.0, "float"),
}


def indicators(df, hora_entrada, dia_set, hold_bars, umbral_ret):
    day_key = df.index.normalize()

    # Cierre de cada sesion (dia de trading) usando solo barras ya cerradas
    # dentro de ese dia; no se usa ninguna barra futura.
    daily_close = df["close"].groupby(day_key).last()

    prev_close_1 = daily_close.shift(1)   # cierre de la sesion anterior (ayer)
    prev_close_2 = daily_close.shift(2)   # cierre de dos sesiones atras (anteayer)

    prev_session_return_daily = prev_close_1 / prev_close_2 - 1.0

    # Se propaga el retorno de la sesion previa (ya conocido al abrir la
    # sesion actual) a todas las barras horarias de esa sesion.
    prev_session_return = pd.Series(
        prev_session_return_daily.reindex(day_key).to_numpy(),
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["prev_session_return"] = prev_session_return
    out["hour"] = df.index.hour.astype(float)
    out["dayofweek"] = df.index.dayofweek.astype(float)
    return out


def generate_signals(df, hora_entrada, dia_set, hold_bars, umbral_ret):
    ind = indicators(df, hora_entrada, dia_set, hold_bars, umbral_ret)

    hora_i = int(round(hora_entrada))
    dia_i = int(round(dia_set))
    hold = max(1, int(round(hold_bars)))

    # pandas: Monday=0 ... Sunday=6, por lo que dia_set=1/2/3 corresponde
    # directamente a martes/miercoles/jueves.
    day_match = pd.Series(df.index.dayofweek == dia_i, index=df.index)
    hour_match = pd.Series(df.index.hour == hora_i, index=df.index)

    flow_cond = (ind["prev_session_return"] < umbral_ret).fillna(False)

    entries = (day_match & hour_match & flow_cond).fillna(False)
    entries = entries.astype(bool)

    # Salida puramente temporal: hold_bars barras despues de cada entrada.
    exits = entries.shift(hold).fillna(False).astype(bool)

    return entries, exits