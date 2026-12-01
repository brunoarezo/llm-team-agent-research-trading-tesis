import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),
    "umbral_debilidad": (0.1, 2.5, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (2, 18, "int"),
}


def _daily_close_and_return(df):
    """Cierre de cada día natural y su retorno respecto al día natural
    anterior, ambos indexados por fecha de día (sin hora)."""
    day = df.index.normalize()
    daily_close = df["close"].groupby(day).last()
    daily_return = daily_close.pct_change()
    return day, daily_close, daily_return


def indicators(df, dia_objetivo, umbral_debilidad, n_vol, hold_bars):
    day, daily_close, daily_return = _daily_close_and_return(df)

    # Desviación típica de los retornos diarios sobre n_vol días, calculada
    # únicamente con información ya cerrada (sin el día en curso).
    daily_vol = daily_return.rolling(n_vol, min_periods=n_vol).std()

    # Para no mirar el día en curso: el retorno y la vol relevantes en la
    # barra actual son los del ÚLTIMO día natural ya cerrado antes de hoy.
    # Se desplazan una posición para que, al día de hoy, se asignen los
    # valores calculados con datos hasta ayer (inclusive).
    prev_day_return = daily_return.shift(1)
    prev_day_vol = daily_vol.shift(1)

    # Mapear estas series diarias (indexadas por día) a cada barra de 4h
    # usando el día natural de esa barra -> reindex por 'day'.
    ret_por_barra = prev_day_return.reindex(day).to_numpy()
    vol_por_barra = prev_day_vol.reindex(day).to_numpy()

    z_score = ret_por_barra / vol_por_barra

    out = pd.DataFrame(
        {
            "dia_semana": df.index.dayofweek,
            "retorno_dia_previo": ret_por_barra,
            "vol_diaria": vol_por_barra,
            "z_score_debilidad": z_score,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_objetivo, umbral_debilidad, n_vol, hold_bars):
    ind = indicators(df, dia_objetivo, umbral_debilidad, n_vol, hold_bars)

    day = df.index.normalize()
    # Primera barra de cada día natural.
    es_primera_barra_del_dia = day.to_series(index=df.index).ne(
        day.to_series(index=df.index).shift(1)
    )
    es_primera_barra_del_dia.iloc[0] = True

    es_dia_objetivo = ind["dia_semana"] == dia_objetivo

    debilidad = ind["z_score_debilidad"] < -umbral_debilidad

    entries = (
        es_primera_barra_del_dia.to_numpy()
        & es_dia_objetivo.to_numpy()
        & debilidad.to_numpy()
    )
    entries = pd.Series(entries, index=df.index).fillna(False)

    # Salida por tiempo: hold_bars barras de 4h después de cada entrada.
    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits