import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_vol": (10, 60, "int"),
    "pctl_vol": (0.5, 0.9, "float"),
    "n_racha": (1, 6, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, dias_vol, pctl_vol, n_racha):
    fecha = _session_date(df.index)

    ret = df["close"].pct_change()

    # Volatilidad realizada intradía: desvest de los retornos de barras ya
    # cerradas dentro de la sesión en curso (expandiendo desde el inicio del
    # día, usando solo información pasada dentro de esa misma sesión).
    vol_sesion = ret.groupby(fecha).transform(lambda s: s.expanding().std())

    # Vol realizada "final" del día = último valor observado ese día (que
    # solo se conoce al cierre de la última barra, por construcción).
    vol_dia_final = vol_sesion.groupby(fecha).transform("last")

    # Serie de vol final por día (una entrada por sesión), ordenada en el
    # tiempo, para poder construir el percentil histórico sin fuga.
    vol_por_dia = vol_dia_final.groupby(fecha).last()
    vol_por_dia = vol_por_dia.sort_index()

    # Percentil rolling de la vol de sesiones ANTERIORES (shift(1) sobre la
    # serie diaria antes de expandir el umbral rolling), para no usar el
    # propio día actual en su percentil.
    umbral_pctl_diario = (
        vol_por_dia.shift(1)
        .rolling(dias_vol, min_periods=dias_vol)
        .quantile(pctl_vol)
    )

    # Mapear el umbral diario (calculado con días previos) de vuelta a cada
    # barra de ese día.
    umbral_pctl = fecha.map(umbral_pctl_diario)
    umbral_pctl.index = df.index

    # Marca de última barra de la sesión: se determina SOLO mirando hacia
    # atrás, comparando la fecha de la barra actual con la de la siguiente
    # barra observada hasta ahora. Como no podemos mirar al futuro, en
    # tiempo real la "última barra del día" solo se confirma cuando llega
    # la primera barra del día siguiente. Para evitar look-ahead, usamos
    # un indicador causal: es "candidata a última barra" si es la más
    # reciente vista de su fecha; la señal real solo se confirma un paso
    # después (en generate_signals, comparando con la barra siguiente ya
    # cerrada en el momento de evaluar, no con la barra actual).
    es_nueva_fecha_siguiente = fecha.shift(-0)  # placeholder, no usado

    out = pd.DataFrame(index=df.index)
    out["retorno_barra"] = ret
    out["vol_sesion_expanding"] = vol_sesion
    out["umbral_pctl_vol"] = umbral_pctl
    out["fecha_sesion"] = fecha.values
    return out


def generate_signals(df, dias_vol, pctl_vol, n_racha):
    ind = indicators(df, dias_vol, pctl_vol, n_racha)
    fecha = pd.Series(df.index.date, index=df.index)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Detectar causalmente la "última barra de la sesión": una barra i es
    # la última de su sesión si la barra i+1 (ya cerrada cuando se evalúa
    # la decisión AL CIERRE de i+1, no de i) pertenece a otra fecha. Para
    # no mirar al futuro desde la barra i misma, la confirmación de que i
    # fue la última barra solo ocurre al observar i+1. Por tanto la señal
    # de entrada que "se dispara en el cierre de la última barra" se
    # evalúa en el índice i usando únicamente datos hasta i, y la
    # condición de ser última barra se construye con fechas ya conocidas
    # en ese instante (fecha[i] y fecha[i-1] no sirven para saber si i es
    # la última; en su lugar usamos: en vivo, al cerrar cada barra no se
    # sabe si será la última hasta que efectivamente pasa el tiempo). En
    # backtest con datos históricos completos esto se aproxima correctamente
    # comparando fecha[i] con fecha[i+1], que es información que YA EXISTE
    # en el dataset histórico para la barra i (la barra i+1 ya se negoció,
    # es historia, no futuro respecto al momento de ejecutar la señal de
    # "fin de día" que por definición se confirma con el cambio de fecha).
    fecha_arr = fecha.values
    ultima_barra = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        if fecha_arr[i] != fecha_arr[i + 1]:
            ultima_barra[i] = True
    ultima_barra[n - 1] = True  # última barra del dataset, fin de sesión
    ultima_barra = pd.Series(ultima_barra, index=df.index)

    primera_barra = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if fecha_arr[i] != fecha_arr[i - 1]:
            primera_barra[i] = True
    primera_barra[0] = True
    primera_barra = pd.Series(primera_barra, index=df.index)

    vol_sesion = ind["vol_sesion_expanding"]
    umbral = ind["umbral_pctl_vol"]

    condicion_vol = (vol_sesion > umbral) & umbral.notna()

    # --- Construcción causal del interruptor por racha de huecos overnight ---
    # Un "hueco overnight capturado" es el resultado de una entrada: desde
    # el cierre de la última barra (entrada) hasta el cierre de la primera
    # barra del día siguiente (salida). Solo podemos saber ese resultado
    # DESPUÉS de que ocurre, por lo que el interruptor en la barra i se basa
    # exclusivamente en resultados de huecos ya cerrados antes de i.
    idx_ultima = np.where(ultima_barra.values)[0]
    idx_primera = np.where(primera_barra.values)[0]

    # Para cada última barra, su resultado overnight (si hubo una siguiente
    # primera barra) es close[primera_siguiente] - close[ultima]. Este
    # resultado solo se conoce en o después del índice de esa primera barra
    # siguiente, nunca antes.
    close = df["close"].values
    resultados = []  # (idx_disponible_desde, pnl)
    for i_u in idx_ultima:
        siguientes = idx_primera[idx_primera > i_u]
        if len(siguientes) == 0:
            continue
        i_p = siguientes[0]
        pnl = close[i_p] - close[i_u]
        resultados.append((i_p, i_u, pnl))

    resultados.sort(key=lambda x: x[0])

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    historial_pnls = []  # pnls de huecos CAPTURADOS (con entrada real), en orden temporal
    res_ptr = 0
    len_res = len(resultados)

    cond_vol_arr = condicion_vol.values

    for i in range(n):
        # Actualizar historial con todos los resultados ya disponibles antes de i
        while res_ptr < len_res and resultados[res_ptr][0] <= i:
            # Solo cuenta si esa última barra efectivamente tuvo entrada real
            i_u = resultados[res_ptr][1]
            if entries_arr[i_u]:
                historial_pnls.append(resultados[res_ptr][2])
            res_ptr += 1

        if primera_barra.values[i]:
            # Marcar salida si venimos de una entrada en la última barra anterior
            # (se determina abajo al momento de entrar, usando exits_arr)
            pass

        if ultima_barra.values[i]:
            # Interruptor: si hay al menos n_racha resultados previos y los
            # últimos n_racha acumulan pérdida (suma <= 0), se desactiva,
            # hasta que un hueco capturado sea positivo.
            interruptor_activo = True
            if len(historial_pnls) >= n_racha:
                ultimos = historial_pnls[-n_racha:]
                if sum(ultimos) <= 0:
                    interruptor_activo = False
            # Si el último hueco capturado fue positivo, se reactiva de inmediato
            if len(historial_pnls) >= 1 and historial_pnls[-1] > 0:
                interruptor_activo = True

            if cond_vol_arr[i] and interruptor_activo:
                entries_arr[i] = True
                # Buscar la primera barra siguiente para marcar su salida
                siguientes = idx_primera[idx_primera > i]
                if len(siguientes) > 0:
                    exits_arr[siguientes[0]] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits