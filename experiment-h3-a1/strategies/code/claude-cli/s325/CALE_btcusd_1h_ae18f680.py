import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (4, 6, "int"),
    "n_filtro": (6, 48, "int"),
    "umbral_caida": (0.02, 0.15, "float"),
    "hold_bars": (24, 60, "int"),
}


def indicators(df, dia_entrada, n_filtro, umbral_caida, hold_bars):
    close = df["close"]

    # Retorno acumulado de las ultimas n_filtro barras CERRADAS (sin incluir la actual)
    ret_pasado = close.shift(1) / close.shift(1 + n_filtro) - 1.0

    dia_semana = pd.Series(df.index.dayofweek, index=df.index)

    # Marca la barra actual si es del dia objetivo Y la siguiente barra ya
    # pertenece a otro dia (usando solo informacion disponible al cierre de
    # la barra actual: su propio dia y el dia de la barra anterior no sirven
    # para detectar el "ultimo" del dia sin mirar al futuro, asi que en su
    # lugar usamos el cambio de dia respecto a la barra previa para marcar
    # el PRIMER cierre de un nuevo dia, y disparamos la entrada un paso mas
    # tarde con esa informacion ya confirmada).
    dia_cambio = dia_semana.ne(dia_semana.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ret_pasado"] = ret_pasado
    out["dia_semana"] = dia_semana
    out["dia_cambio"] = dia_cambio.astype(float)
    out["umbral_caida"] = umbral_caida
    out["dia_entrada"] = float(dia_entrada)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, dia_entrada, n_filtro, umbral_caida, hold_bars):
    n = len(df)
    close = df["close"]

    ret_pasado = close.shift(1) / close.shift(1 + n_filtro) - 1.0

    dia_semana = pd.Series(df.index.dayofweek, index=df.index)
    # Cambio de dia detectado en la barra actual respecto a la anterior
    dia_cambio = dia_semana.ne(dia_semana.shift(1))

    # La barra "actual" pertenece al dia siguiente al de entrada (dia_entrada+1
    # modulo 7): cuando eso ocurre y hay un cambio de dia, la barra INMEDIATA
    # ANTERIOR fue el cierre del dia_entrada. Como no podemos usar shift(-1)
    # para "adelantar" esa senal a la barra anterior sin mirar al futuro,
    # en su lugar generamos la entrada en la PRIMERA barra del dia siguiente
    # a dia_entrada (que es informacion ya confirmada al cierre de esa barra:
    # sabemos que la barra anterior, ya cerrada, fue el ultimo cierre del
    # dia_entrada). La entrada se ejecuta al cierre de esta barra, replicando
    # "cierre de la ultima barra del dia_entrada" con un desfase de una barra
    # pero sin usar informacion futura.
    dia_siguiente = (dia_entrada + 1) % 7
    es_inicio_dia_siguiente = dia_cambio & (dia_semana == dia_siguiente)

    filtro_ok = ret_pasado > -umbral_caida

    entries = (es_inicio_dia_siguiente & filtro_ok).fillna(False)

    # Salida hold_bars barras despues de la entrada
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + int(hold_bars)
    exit_positions = exit_positions[exit_positions < n]

    exits = pd.Series(False, index=df.index)
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits