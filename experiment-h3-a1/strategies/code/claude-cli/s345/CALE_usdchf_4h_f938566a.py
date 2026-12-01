import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_barras": (6, 18, "int"),        # barras de 4h a mantener la posicion (1 a 3 dias)
    "umbral_retorno": (0.0, 0.02, "float"),  # magnitud minima de retorno semanal negativo exigido
}


def _calcular_series(df):
    """Calcula, de forma causal, el id de semana, el primer cierre de cada
    semana y el retorno 'en curso' de la semana respecto a ese primer
    cierre. Todo se construye solo con informacion disponible hasta la
    barra actual: el primer cierre de la semana ya ocurrio al momento de
    cualquier barra posterior de esa misma semana, y el retorno en curso
    usa el cierre actual, nunca uno futuro."""
    idx = df.index
    iso = idx.isocalendar()
    week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_id = pd.Series(week_id.values, index=idx)

    # Primer cierre de cada semana: transform('first') solo usa la barra
    # inicial del grupo, que siempre antecede (o coincide con) la barra
    # actual dentro de la misma semana -> no hay fuga de futuro.
    week_first_close = df.groupby(week_id)["close"].transform("first")

    # Retorno "en curso" de la semana: en cualquier barra solo depende del
    # cierre actual y del primer cierre de esa semana (ambos ya conocidos
    # en ese instante). Cuando la barra es la ultima de la semana, este
    # valor coincide exactamente con el retorno semanal completo.
    running_return = df["close"] / week_first_close - 1.0

    # Primera barra de cada semana (barra ya cerrada de la semana nueva).
    first_bar_of_week = week_id.ne(week_id.shift(1))
    first_bar_of_week.iloc[0] = False

    return week_id, week_first_close, running_return, first_bar_of_week


def indicators(df, hold_barras, umbral_retorno):
    week_id, week_first_close, running_return, first_bar_of_week = _calcular_series(df)

    # Retorno de la semana PREVIA ya cerrada: el valor de running_return
    # en la barra anterior corresponde a la ultima barra de la semana
    # previa (si la barra actual es la primera de una semana nueva), que
    # ya es el retorno semanal completo y pertenece estrictamente al
    # pasado.
    prev_week_return = running_return.shift(1)

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id.astype(float)
    out["week_first_close"] = week_first_close
    out["running_return"] = running_return
    out["prev_week_return"] = prev_week_return
    out["first_bar_of_week"] = first_bar_of_week.astype(float)
    out["umbral_retorno"] = float(umbral_retorno)
    out["hold_barras"] = float(hold_barras)
    return out


def generate_signals(df, hold_barras, umbral_retorno):
    _, _, running_return, first_bar_of_week = _calcular_series(df)
    prev_week_return = running_return.shift(1)

    entries = first_bar_of_week & (prev_week_return < -umbral_retorno)
    entries = entries.fillna(False).astype(bool)

    # Salida puramente temporal: hold_barras barras despues de la entrada.
    # El shift hacia adelante en el tiempo solo mira entradas pasadas, no
    # introduce informacion futura.
    exits = entries.shift(hold_barras).fillna(False).astype(bool)

    return entries, exits