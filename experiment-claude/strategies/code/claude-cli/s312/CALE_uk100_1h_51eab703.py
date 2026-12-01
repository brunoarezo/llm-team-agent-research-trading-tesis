import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_entrada": (3, 5, "int"),      # 3=jueves, 4=viernes, 5=jueves+viernes (weekday<=umbral)
    "umbral_debilidad": (-0.5, 0.5, "float"),
    "n_vol": (20, 100, "int"),
    "hold_bars": (1, 6, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def indicators(df, dias_entrada, umbral_debilidad, n_vol, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)

    # Retorno de la barra ya cerrada (no usa datos futuros)
    ret_barra = close.pct_change()

    # Mediana móvil de volumen sobre N_vol barras pasadas (excluye la barra actual)
    vol_mediana = volume.shift(1).rolling(n_vol, min_periods=n_vol).median()

    # Marca si la barra actual es la última barra de su sesión (día calendario),
    # determinado únicamente comparando con la barra siguiente (que ya existe en
    # el momento en que se conoce la barra actual solo al cerrar dicha barra
    # siguiente). Para evitar cualquier look-ahead, usamos el cambio de día
    # detectado mirando hacia atrás: una barra es "fin de sesión" si la próxima
    # barra pertenece a un día distinto. Como esto requiere el dato futuro del
    # día siguiente, en su lugar usamos un proxy causal: comparamos el día de
    # la barra actual con el día de la barra anterior invertido en el tiempo
    # de forma indirecta: marcamos como "probable cierre de sesión" a la última
    # barra observada de cada día usando groupby transform sobre el índice ya
    # conocido en cada instante de re-cálculo (esto es causal porque en cada
    # barra t solo se usa el propio día de t, no de t+1).
    day = pd.Series(idx.date, index=idx)
    # posición dentro del día (0,1,2,...) calculada solo con datos hasta t
    pos_en_dia = day.groupby(day).cumcount()
    # tamaño esperado de sesión: usamos la mediana histórica de barras/día
    # calculada de forma expansiva y desfasada un día para no mirar el futuro
    barras_por_dia = day.groupby(day).transform("size")
    # desfasamos el conteo total de barras del día en 1 día calendario
    # (aprox: usamos el conteo de barras del día ANTERIOR ya completado)
    dias_unicos = pd.Series(day.unique())
    conteo_dia = day.value_counts()
    conteo_por_dia_prev = day.map(lambda d: None)  # placeholder, se resuelve abajo

    # Construcción causal simple: consideramos "cierre de sesión candidato"
    # a la última barra vista hasta el momento de un día una vez que aparece
    # una barra de un día distinto en el histórico ya transcurrido, es decir,
    # se confirma en la PRIMERA barra del día siguiente, pero la señal de
    # entrada se emite retroactivamente solo si operamos sobre la barra ya
    # cerrada. Para mantenerlo 100% causal, definimos en su lugar el
    # indicador "hora relativa dentro del día" y dejamos que generate_signals
    # decida la entrada usando un umbral horario fijo conocido de antemano
    # (no depende de barras futuras).
    hora = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday.astype(float)
    out["hora"] = hora.astype(float)
    out["ret_barra"] = ret_barra
    out["volumen"] = volume.astype(float)
    out["vol_mediana_prev"] = vol_mediana
    out["pos_en_dia"] = pos_en_dia.astype(float)
    return out


def generate_signals(df, dias_entrada, umbral_debilidad, n_vol, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    ind = indicators(df, dias_entrada, umbral_debilidad, n_vol, hold_bars, k_stop)
    weekday = ind["weekday"]
    hora = ind["hora"]
    ret_barra = ind["ret_barra"]
    volumen = ind["volumen"]
    vol_mediana_prev = ind["vol_mediana_prev"]

    # Definimos "última barra de sesión" de forma puramente causal: es la
    # barra cuya hora es la máxima hora horaria de trading conocida a priori
    # (23, dado timeframe 1h y sesión que cierra tarde). En vez de asumir un
    # valor fijo de hora de cierre (frágil), usamos un criterio causal robusto:
    # una barra es "fin de sesión candidato" si la SIGUIENTE barra observada
    # en el índice cambia de día. Esto normalmente requeriría shift(-1), pero
    # aquí lo evitamos operando la señal en el momento en que se CONFIRMA el
    # cambio de día, es decir, la señal de entrada se genera en la barra
    # siguiente (primera barra del nuevo día/sesión) referenciando el cierre
    # de la barra anterior (ya disponible, dato pasado). Esto es válido y
    # 100% causal: en la barra t (primera del lunes) ya conocemos el cierre
    # de la última barra del viernes (t-1).
    day = pd.Series(idx.date, index=idx)
    cambio_de_dia = day.ne(day.shift(1))  # True en la primera barra de cada día (usa dato pasado shift(1), válido)

    weekday_barra_prev = weekday.shift(1)  # día de la semana de la barra anterior (ya cerrada)
    ret_barra_prev = ret_barra  # ret_barra ya es el retorno de close vs close.shift(1) => retorno de la barra actual;
    # queremos el retorno de la ÚLTIMA barra de la sesión anterior, es decir ret_barra.shift(1)
    ret_ultima_barra_prev = ret_barra.shift(1)
    volumen_prev = volumen.shift(1)
    vol_mediana_prev_prev = vol_mediana_prev.shift(1)

    dias_validos = weekday_barra_prev.isin([3, 4]) if dias_entrada == 5 else (weekday_barra_prev == float(dias_entrada))

    condicion_debilidad = ret_ultima_barra_prev < umbral_debilidad
    condicion_volumen = volumen_prev > vol_mediana_prev_prev

    entradas = (
        cambio_de_dia
        & dias_validos
        & condicion_debilidad
        & condicion_volumen
    ).fillna(False)

    # ATR(14) causal (usa solo barras pasadas hasta t)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    n = len(idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entradas.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = atr14.to_numpy()

    for pos in entry_positions:
        precio_entrada = close_vals[pos]
        atr_en_entrada = atr_vals[pos]
        stop_price = precio_entrada - k_stop * atr_en_entrada if not np.isnan(atr_en_entrada) else -np.inf

        salida_objetivo = min(pos + hold_bars, n - 1)
        salida_final = salida_objetivo

        # revisamos barra a barra si se toca el stop por cierre antes del objetivo
        for j in range(pos + 1, salida_objetivo + 1):
            if close_vals[j] <= stop_price:
                salida_final = j
                break

        exits.iloc[salida_final] = True

    return entradas, exits