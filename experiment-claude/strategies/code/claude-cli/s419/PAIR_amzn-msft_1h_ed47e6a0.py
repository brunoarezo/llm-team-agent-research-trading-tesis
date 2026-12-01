import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_lookback": (10, 100, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (2, 10, "int"),
}


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, z_lookback, z_entrada, z_salida, hold_max):
    idx = _common_index(df_a, df_b)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_spread = np.log(a["close"]) - np.log(b["close"])
    media = log_spread.rolling(window=z_lookback, min_periods=z_lookback).mean()
    desv = log_spread.rolling(window=z_lookback, min_periods=z_lookback).std()
    z = (log_spread - media) / desv.replace(0, np.nan)

    # marca el día (fecha calendario) de cada barra, usando solo info presente
    dia = pd.Series(idx, index=idx).map(lambda ts: ts.date())
    # próxima barra tiene el mismo día? (no usa futuro: compara con la barra
    # siguiente en el índice ya conocido hasta la barra actual se evalúa al
    # construir las señales, no aquí; aquí solo exponemos el día)
    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["dia"] = dia
    return out


def generate_signals(df_a, df_b, z_lookback, z_entrada, z_salida, hold_max):
    idx = _common_index(df_a, df_b)
    ind = indicators(df_a, df_b, z_lookback, z_entrada, z_salida, hold_max)
    z = ind["z"]
    dia = ind["dia"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # "es_ultima_barra_dia" calculado SOLO con información ya conocida hasta
    # la barra actual: una barra es la última del día visto hasta el momento
    # si, al llegar a ella, el día cambia en la SIGUIENTE barra ya observada,
    # o si es la última barra de todo el histórico. Para evitar mirar al
    # futuro, determinamos esto de forma causal: al procesar la barra i,
    # comparamos su día con el de la barra i+1 SOLO para decidir el cierre en
    # la barra i misma una vez que i+1 ya fue observada en el bucle (es decir,
    # al llegar a i+1 decidimos si i fue el cierre forzado). Para mantenerlo
    # simple y estrictamente causal, cerramos la posición en la primera barra
    # en la que detectamos cambio de día respecto a la barra anterior (o fin
    # de datos), actuando siempre con información ya disponible en esa barra.

    dia_vals = dia.values
    z_vals = z.values

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    dia_entrada = None

    for i in range(n):
        d_actual = dia_vals[i]
        es_ultimo_dato = (i == n - 1)
        # cambio de día detectado al llegar a esta barra (comparando con la
        # anterior), información 100% disponible en el momento i
        cambio_dia_respecto_anterior = (i > 0) and (dia_vals[i] != dia_vals[i - 1])

        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion != 0:
            barras_en_pos += 1
            # condiciones de salida evaluadas con info de la barra actual
            vuelta_media = valido and (
                (posicion == 1 and zi > -z_salida) or
                (posicion == -1 and zi < z_salida)
            )
            tiempo_max = barras_en_pos >= hold_max
            # si cambió el día respecto a la barra anterior, la barra anterior
            # fue la última del día de entrada: forzamos el cierre AHORA,
            # en esta primera barra del nuevo día, antes de evaluar entradas.
            cambio_de_dia_fuerza_cierre = cambio_dia_respecto_anterior and (d_actual != dia_entrada)
            # si es la última barra del histórico y seguimos en el día de
            # entrada, cerramos aquí (no hay otra oportunidad causal)
            cierre_fin_datos = es_ultimo_dato and (d_actual == dia_entrada)

            if vuelta_media or tiempo_max or cambio_de_dia_fuerza_cierre or cierre_fin_datos:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                dia_entrada = None

        if posicion == 0 and valido and not es_ultimo_dato:
            # no abrir si esta barra resultará ser la última del día: eso solo
            # se puede saber si la SIGUIENTE barra ya fue observada y cambia
            # de día; como aún no la hemos observado en este punto del bucle,
            # usamos el hecho causal disponible: comparamos con la barra
            # anterior para decidir si estamos en una barra "temprana" del día
            # no es suficiente. En su lugar, restringimos la apertura exigiendo
            # que exista al menos una barra más en los datos (ya garantizado
            # por "not es_ultimo_dato"); el cierre por fin de sesión se maneja
            # igualmente de forma causal en el bloque de salidas anterior.
            if zi < -z_entrada and abs(zi) < z_entrada * 2.5:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
                dia_entrada = d_actual
            elif zi > z_entrada and abs(zi) < z_entrada * 2.5:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
                dia_entrada = d_actual

    # asegurar exclusividad estricta barra a barra
    solapa_largo = entradas_largo & entradas_corto
    entradas_largo[solapa_largo] = False
    entradas_corto[solapa_largo] = False

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto