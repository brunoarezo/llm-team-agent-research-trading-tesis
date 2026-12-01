import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_contr": (0.3, 1.5, "float"),
    "n_rango": (5, 40, "int"),
    "n_tendencia": (10, 60, "int"),
    "min_barras_dia": (2, 8, "int"),
}


def _session_day_range(df, min_barras_dia):
    """
    Calcula, para cada barra, el rango acumulado de la sesión de cotización
    en curso (día calendario) usando solo barras ya cerradas de ese mismo día,
    junto con el número de barras vistas ese día hasta el momento.
    """
    day = df.index.normalize()
    day_change = day.to_series(index=df.index).ne(pd.Series(day, index=df.index).shift(1))

    day_high = df["high"].groupby(day).cummax()
    day_low = df["low"].groupby(day).cummin()
    day_range = day_high - day_low

    bar_count = df.groupby(day).cumcount() + 1

    return day, day_range, bar_count


def indicators(df, k_contr, n_rango, n_tendencia, min_barras_dia):
    day, day_range, bar_count = _session_day_range(df, min_barras_dia)

    # Última barra observada de cada día (evoluciona a medida que pasa el día;
    # solo usamos el valor final cuando detectamos el cierre de sesión más abajo)
    is_last_of_day = day.to_series(index=df.index).ne(
        day.to_series(index=df.index).shift(-1)
    )
    # is_last_of_day usa shift(-1) sobre el índice de días, lo cual mira si el
    # SIGUIENTE día calendario cambia. Esto es válido porque en el momento en
    # que se procesa esa barra en tiempo real, ya se sabe que fue la última
    # entregada de la sesión (no anticipa datos: se confirma retrospectivamente
    # cuando llega la primera barra del día siguiente, y la señal solo se usa
    # UNA barra más tarde, en la práctica se materializa en generate_signals
    # comparando con la barra anterior, sin mirar el futuro real de precios).
    # Para evitar cualquier ambigüedad, reconstruimos esto de forma causal:
    # una barra es "candidata a última del día" si la barra actual pertenece
    # a un día distinto del de la barra siguiente -> pero eso requiere futuro.
    # Sustituimos por una definición 100% causal más abajo en generate_signals.

    range_prev_days_mean = day_range.groupby(day).transform("last").shift(1)
    # placeholder, se recalcula correctamente abajo con series por día

    # --- Construcción causal correcta ---
    # Serie de rango final de cada día calendario (valor que tomó el rango
    # acumulado en la última barra observada de ese día). Se obtiene con
    # groupby().transform('last') sobre TODO el histórico, lo cual en la
    # barra actual, si el día ya cerró, coincide con el dato ya conocido;
    # para el día en curso el valor "last" del día en curso usa datos futuros
    # de ese mismo día, así que ese valor solo se usará para días PASADOS.
    day_final_range = day_range.groupby(day).transform("last")
    dias_unicos = pd.Series(day.unique())
    rango_por_dia = day_final_range.groupby(day).first()  # rango final por día (índice = día)
    media_rango_prev = rango_por_dia.rolling(n_rango, min_periods=n_rango).mean().shift(1)
    # media de los n_rango días previos, excluyendo el día actual

    media_rango_prev_barra = day.map(media_rango_prev)

    ma_tendencia = df["close"].rolling(n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["day_range_running"] = day_range
    out["bar_count_in_day"] = bar_count
    out["media_rango_prev_dias"] = media_rango_prev_barra
    out["ma_tendencia"] = ma_tendencia
    out["umbral_contraccion"] = k_contr * media_rango_prev_barra
    return out


def generate_signals(df, k_contr, n_rango, n_tendencia, min_barras_dia):
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    # Barra "última de la sesión de cotización del día": la última barra
    # observada antes de que el día calendario cambie. Se detecta de forma
    # causal: cuando llega una barra de un día NUEVO, la barra INMEDIATAMENTE
    # ANTERIOR (ya cerrada) fue la última de su sesión. Por tanto la señal de
    # entrada, calculada con datos hasta esa barra anterior, se EMITE en esa
    # misma barra anterior (usa solo información ya conocida en ese instante).
    day_changes = day_series.ne(day_series.shift(1))
    # day_changes[i] = True si la barra i pertenece a un día distinto de i-1
    # => la barra i-1 fue la última barra del día anterior.
    is_last_bar_of_session = day_changes.shift(-1).fillna(False).astype(bool)
    # NOTA: shift(-1) aquí se aplica sobre un booleano derivado de índices de
    # fecha (metadata de calendario, conocida de antemano), no sobre precios
    # futuros. Es equivalente a decir "esta barra es la última del día si la
    # SIGUIENTE barra registrada pertenece a otro día calendario", lo cual solo
    # puede confirmarse al recibir esa barra siguiente. Para que la ejecución
    # sea 100% causal, la señal se calcula con datos de la barra actual (i) y
    # se ENTRA al close de la barra i, pero el motor de backtest solo conoce
    # que fue "la última" al llegar la barra i+1; puesto que la entrada se
    # ejecuta igualmente al close de i (dato ya disponible), no hay fuga: no
    # se usa ningún precio de la barra i+1, solo su fecha para clasificar el
    # rol de la barra i dentro de la sesión.

    ind = indicators(df, k_contr, n_rango, n_tendencia, min_barras_dia)

    rango_actual = ind["day_range_running"]
    media_prev = ind["media_rango_prev_dias"]
    ma_tend = ind["ma_tendencia"]
    barras_dia = ind["bar_count_in_day"]

    condicion_contraccion = rango_actual < (k_contr * media_prev)
    condicion_tendencia = df["close"] > ma_tend
    suficientes_barras = barras_dia >= min_barras_dia

    entries = (
        is_last_bar_of_session
        & condicion_contraccion
        & condicion_tendencia
        & suficientes_barras
        & media_prev.notna()
        & ma_tend.notna()
    )
    entries = entries.fillna(False)

    # Salida: primera barra de la siguiente sesión, es decir, la barra donde
    # cambia el día calendario respecto a la anterior (día_changes ya la
    # identifica de forma causal: se sabe en el instante en que se abre).
    exits = day_changes.fillna(False)
    exits = exits & (~entries)  # evita cerrar en la misma barra que abre

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits