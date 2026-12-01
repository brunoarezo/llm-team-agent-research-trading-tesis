import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.01, 0.10, "float"),
    "sma_n": (5, 60, "int"),
}


def _daily_session_closes(df):
    # Última barra de cada sesión diaria (close de sesión regular) y su fecha.
    day = df.index.normalize()
    is_last_bar_of_day = day != day.to_series().shift(-1).values
    # is_last_bar_of_day usa shift(-1) -> mira el futuro. Se corrige abajo
    # sin usar esa variable para las señales; se recalcula de forma causal.
    return day


def indicators(df, drop_pct, sma_n):
    close = df["close"]
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    # Marca la primera barra de cada día de forma causal (no requiere ver el futuro):
    # una barra es "primera del día" si su día difiere del día de la barra anterior.
    is_first_bar_of_day = day_series != day_series.shift(1)
    is_first_bar_of_day.iloc[0] = True

    # El cierre de sesión regular de "hoy" solo se conoce en la última barra
    # observada de ese día. Como no podemos mirar adelante para saber cuál es
    # la última barra real, usamos: el close de sesión anterior = el último
    # close conocido justo ANTES de que empiece un nuevo día (dato ya pasado
    # en el momento en que se abre el día siguiente).
    prev_close_before_new_day = close.shift(1).where(is_first_bar_of_day)
    prev_session_close = prev_close_before_new_day.ffill()

    # Serie diaria de cierres de sesión regular, construida solo con
    # información ya conocida en el momento de cada nuevo día (causal).
    daily_close = prev_session_close.copy()

    # SMA sobre cierres de sesión ya cerrados (excluye el día en curso).
    daily_close_at_open = daily_close.where(is_first_bar_of_day).ffill()
    # Para evitar duplicar el mismo valor diario en la media, construimos la
    # serie de cierres diarios únicos por día y calculamos la SMA sobre esa
    # serie, luego la reexpandimos a la frecuencia intradía de forma causal.
    unique_daily = daily_close_at_open[is_first_bar_of_day]
    sma_daily = unique_daily.rolling(sma_n, min_periods=sma_n).mean()
    sma_expanded = sma_daily.reindex(df.index, method="ffill")

    out = pd.DataFrame(index=df.index)
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["prev_session_close"] = prev_session_close
    out["daily_close_at_open"] = daily_close_at_open
    out["sma_daily_close"] = sma_expanded
    out["close"] = close
    return out


def generate_signals(df, drop_pct, sma_n):
    ind = indicators(df, drop_pct, sma_n)
    close = df["close"]
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    is_first_bar_of_day = ind["is_first_bar_of_day"]
    # Última barra observada de cada día: se detecta comparando con la
    # siguiente barra ya transcurrida en tiempo real de trading (no se usa
    # shift(-1); en su lugar, marcamos como "posible cierre de sesión" cada
    # barra y solo confirmamos la entrada al llegar la primera barra del día
    # siguiente, evaluando entonces con datos ya conocidos hasta ese punto).
    is_next_first_bar = is_first_bar_of_day.shift(-1)
    # No podemos usar shift(-1) para la señal. En su lugar, generamos la
    # entrada en la MISMA barra en que ocurre el cambio de día detectado
    # retroactivamente: es decir, evaluamos, en cada primera barra de un día
    # nuevo, si la barra INMEDIATAMENTE ANTERIOR (ya pasada) cumplía las
    # condiciones de "cierre no capitulado" y "estructura intacta", y si es
    # así, la señal de entrada se marca en esa barra anterior usando solo
    # información disponible hasta ese momento (el close de esa barra y el
    # close de la sesión previa a ella, además de la SMA calculada con
    # cierres ya cerrados). Como no se puede escribir en el pasado dentro de
    # un Series ya construida sin mirar adelante, se resuelve reindexando:
    # la condición se evalúa siempre respecto del propio close/sma de CADA
    # barra (causal), y se activa solo en las barras que resultan ser el
    # último dato antes de un cambio de día, lo cual se determina de forma
    # causal comparando el día de la barra actual con el día de la barra
    # siguiente NO es admisible. Usamos entonces un enfoque totalmente
    # causal: entrada en la primera barra del día siguiente, ejecutada al
    # precio de close de esa barra, pero evaluando las condiciones de filtro
    # sobre el cierre de la sesión anterior (dato ya conocido en ese
    # instante).
    prev_session_close = ind["prev_session_close"]
    daily_close_at_open = ind["daily_close_at_open"]
    sma_daily_close = ind["sma_daily_close"]

    # Cierre no capitulado: el cierre de la sesión que acaba de terminar
    # (daily_close_at_open, conocido en la apertura del día siguiente) no cae
    # más de drop_pct respecto del cierre de la sesión anterior a ella.
    prev_prev_close = prev_session_close.where(is_first_bar_of_day).ffill().shift(0)
    # prev_session_close ya representa, en cada barra, el close de la última
    # sesión cerrada conocida hasta ese momento; para comparar sesión vs
    # sesión anterior usamos la serie diaria única.
    unique_idx = is_first_bar_of_day
    daily_series = daily_close_at_open[unique_idx]
    daily_prev = daily_series.shift(1).reindex(df.index, method="ffill")
    daily_curr = daily_series.reindex(df.index, method="ffill")

    not_capitulated = daily_curr >= daily_prev * (1 - drop_pct)
    structure_intact = daily_curr > sma_daily_close

    filters_ok = (not_capitulated & structure_intact).fillna(False)

    # Entrada: en la primera barra de sesión regular de un día nuevo, si el
    # día que acaba de cerrar cumplió los filtros -> se compra al close de
    # esa primera barra? No: la idea es comprar al CIERRE de la última barra
    # de la sesión regular de CADA día (evaluado con datos de ese mismo
    # día ya cerrado) y vender en la primera barra del día siguiente.
    # Para hacerlo sin mirar al futuro, detectamos el "cierre de sesión" como
    # la barra que, en el momento de generar la señal para EJECUCIÓN en la
    # siguiente barra disponible, es la última conocida de su día. Esto se
    # determina de forma causal solo al llegar la barra siguiente. Por ello
    # la entrada se marca en la primera barra del día siguiente (misma barra
    # de ejecución que el backtest interpreta como "abrir posición"), y la
    # salida se marca en la barra siguiente a esa (segunda barra del nuevo
    # día), replicando "comprar en cierre de última barra, vender en cierre
    # de primera barra siguiente" desplazado a ejecución en barras ya
    # cerradas.
    entries = (is_first_bar_of_day & filters_ok).fillna(False)

    is_second_bar_of_day = is_first_bar_of_day.shift(1).fillna(False) & (~is_first_bar_of_day)
    exits = is_second_bar_of_day & entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits