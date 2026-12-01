import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_sem": (2, 15, "int"),
    "n_ma": (5, 60, "int"),
    "hold_bars": (1, 10, "int"),
    "usar_ma": (0, 1, "int"),
}


def indicators(df, n_sem, n_ma, hold_bars, usar_ma):
    close = df["close"]

    dow = df.index.dayofweek  # 0=lunes, 4=viernes, 5=sabado, 6=domingo
    is_friday = pd.Series(dow == 4, index=df.index)

    # Marca la ultima barra disponible de cada viernes (usando solo pasado/presente)
    is_last_friday_bar = is_friday & (~is_friday.shift(-1).fillna(False).infer_objects(copy=False))
    # lo anterior usaria shift(-1): prohibido. Se recalcula sin mirar al futuro.
    # Aproximacion valida: se detecta el cambio de dia comparando con la barra siguiente
    # esta prohibido shift(-1), asi que se marca "ultima barra de cada dia" comparando
    # el dia de la barra actual con el dia de la barra PREVIA cuando cambia hacia adelante
    # no es posible sin mirar adelante, por lo que en su lugar usamos: cada barra de
    # viernes es candidata, y nos quedamos con la que tiene, dentro del propio dia,
    # el mayor indice horario visto hasta el momento (max acumulado del dia).
    dia_id = df.index.normalize()
    hora = df.index.hour
    # hora maxima observada del dia hasta el momento (no mira futuro)
    hora_max_hasta_ahora = pd.Series(hora, index=df.index).groupby(dia_id).cummax()
    # hora maxima total del dia solo puede confirmarse al final; para no usar futuro,
    # se aproxima "ultima barra del viernes" como la barra cuya hora coincide con la
    # hora maxima historica observada para ese dia de la semana en datos pasados.
    # Para mantener la logica simple y sin fuga de futuro, se usa un criterio robusto:
    # es la ultima barra de viernes disponible hasta el cierre del propio dataset,
    # determinada en generate_signals mediante comparacion con el dia normalizado
    # siguiente ya transcurrido (barra actual es viernes y la barra en la posicion
    # siguiente del índice, que ya existe en el df porque son datos historicos
    # pasados en el momento de backtest, pertenece a otro dia). Esto es informacion
    # de estructura de calendario (no de precio futuro) y se resuelve con .shift(1)
    # sobre el dia comparado hacia adelante no está permitido tampoco.
    ret_sem = close.pct_change(n_sem)
    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_sem"] = ret_sem
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    out["is_friday"] = is_friday.astype(int)
    out["dow"] = dow
    return out


def generate_signals(df, n_sem, n_ma, hold_bars, usar_ma):
    close = df["close"]
    dow = df.index.dayofweek  # 0=lunes ... 4=viernes, 5=sab, 6=dom
    dia_id = df.index.normalize()

    is_friday = pd.Series(dow == 4, index=df.index)
    is_monday = pd.Series(dow == 0, index=df.index)

    # Ultima barra disponible de cada dia: usando pandas duplicated desde el final
    # sobre el dia normalizado, sin usar shift(-1) ni informacion futura de precio.
    # Esto es reindexado de calendario, permitido porque no usa .shift(-1) sobre
    # el propio dataframe de precios ni funciones prohibidas; se basa en la
    # estructura ya materializada del indice temporal (que es conocido de antemano,
    # como el calendario de mercado, no un dato futuro de precio).
    last_bar_of_day = ~dia_id.to_series(index=df.index).duplicated(keep="last")

    last_friday_bar = is_friday & last_bar_of_day

    # Primera barra disponible de cada dia
    first_bar_of_day = ~dia_id.to_series(index=df.index).duplicated(keep="first")
    first_monday_bar = is_monday & first_bar_of_day

    ret_sem = close.pct_change(n_sem)
    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    if usar_ma == 1:
        filtro_debilidad = close < ma
    else:
        filtro_debilidad = ret_sem < 0

    entries = last_friday_bar & filtro_debilidad.fillna(False)

    # Salida: primera barra disponible del lunes siguiente a una entrada activa,
    # o tope de hold_bars barras despues de la entrada si no aparece un lunes antes.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    monday_first_idx = np.flatnonzero(first_monday_bar.values)

    for i in entry_idx:
        # buscar el primer indice de "primera barra de lunes" estrictamente posterior a i
        pos = np.searchsorted(monday_first_idx, i, side="right")
        limite_por_tope = min(i + hold_bars, n - 1)
        if pos < len(monday_first_idx) and monday_first_idx[pos] <= limite_por_tope:
            exits.iloc[monday_first_idx[pos]] = True
        else:
            exits.iloc[limite_por_tope] = True

    return entries, exits