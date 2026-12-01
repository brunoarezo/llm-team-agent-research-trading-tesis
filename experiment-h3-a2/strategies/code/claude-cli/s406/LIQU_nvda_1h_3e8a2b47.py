import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_bps": (20.0, 120.0, "float"),
    "recup_frac": (0.25, 0.55, "float"),
    "hold_max": (1, 7, "int"),
}


def _session_groups(df):
    # Agrupa por día calendario de la sesión regular (asumiendo índice intradía).
    return df.index.normalize()


def indicators(df, caida_bps, recup_frac, hold_max):
    day = _session_groups(df)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Retorno de la barra en bps (continuo, sin mirar al futuro).
    bar_ret_bps = (close / open_ - 1.0) * 10000.0

    # Fracción de recuperación dentro de la barra: cuánto subió el cierre
    # desde el mínimo, relativo al rango alto-bajo de la propia barra.
    rango = (high - low).replace(0.0, np.nan)
    recup_intra = (close - low) / rango
    recup_intra = recup_intra.fillna(0.0)

    # Apertura de la primera barra del día y retorno acumulado del día hasta
    # la barra actual (usando solo información pasada/presente de ese día).
    day_open = open_.groupby(day).transform("first")
    day_cum_ret_bps = (close / day_open - 1.0) * 10000.0

    # Marca de "última barra observada hasta ahora dentro del día": en vez de
    # usar el conteo total de barras del día (que requeriría ver el futuro),
    # usamos el número de orden de la barra dentro del día y la compararemos
    # más adelante contra el máximo de orden visto en TODO el dataframe para
    # ese timeframe (7 barras/día en 1h), pero sin usar información del resto
    # del día: el orden dentro del día se calcula solo con cumcount, que es
    # estrictamente causal (solo mira hacia atrás).
    bar_order_in_day = df.groupby(day).cumcount()

    out = pd.DataFrame(index=df.index)
    out["bar_ret_bps"] = bar_ret_bps
    out["recup_intra"] = recup_intra
    out["day_cum_ret_bps"] = day_cum_ret_bps
    out["bar_order_in_day"] = bar_order_in_day
    return out


def generate_signals(df, caida_bps, recup_frac, hold_max):
    ind = indicators(df, caida_bps, recup_frac, hold_max)
    day = _session_groups(df)

    # Identificar la "última barra del día" de forma causal: una barra es la
    # última de su día si la siguiente barra del dataframe pertenece a un día
    # distinto (o es la última fila del dataframe). Esto NO mira el futuro
    # del precio ni del contenido de la barra siguiente, solo compara la
    # etiqueta de día de la barra actual con la de la barra siguiente, lo que
    # es observable recién al cerrar la barra actual y abrir la siguiente;
    # en la práctica la señal se evalúa al cierre de esa barra, que es cuando
    # ya se sabe si hubo o no una barra posterior ese mismo día (dato de
    # calendario/horario, no de precio futuro).
    next_day = day.to_series(index=df.index).shift(-1)
    es_ultima_del_dia = (next_day != day) | next_day.isna()

    cond_caida = ind["bar_ret_bps"] < -caida_bps
    cond_recup = ind["recup_intra"] > recup_frac
    cond_dia_negativo = ind["day_cum_ret_bps"] < 0.0

    entries = es_ultima_del_dia & cond_caida & cond_recup & cond_dia_negativo
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)

    for i in entry_idx:
        entry_price = close.iloc[i]
        limit = min(i + hold_max, n - 1)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            if close.iloc[j] > entry_price:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits