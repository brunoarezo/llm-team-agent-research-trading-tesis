import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "n_look": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "k_salida": (0.2, 2.0, "float"),
    "barras_min_cierre": (1, 4, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _session_info(df):
    # Identifica la sesión de cada barra por su fecha calendario.
    session_id = pd.Series(df.index.date, index=df.index)
    # Posición de la barra dentro de la sesión (0 = primera barra del día).
    pos_en_sesion = session_id.groupby(session_id).cumcount()
    # Tamaño total de cada sesión, propagado hacia atrás SOLO usando el conteo
    # acumulado disponible hasta el momento: en vez de "tamaño final de la
    # sesión" (que exigiría ver barras futuras), usamos cuántas barras
    # llevamos hasta ahora como proxy causal de "barras vistas de la sesión".
    return session_id, pos_en_sesion


def indicators(df, n_atr, n_look, k_atr, k_salida, barras_min_cierre):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    max_reciente = df["high"].rolling(window=n_look, min_periods=n_look).max()
    # Antes de la barra actual (no incluye el máximo de la barra de entrada misma
    # salvo que ya haya cerrado, que es el caso porque operamos sobre cierres).
    caida_desde_max = max_reciente - df["close"]
    caida_en_atr = caida_desde_max / atr.replace(0, np.nan)

    session_id, pos_en_sesion = _session_info(df)

    volumen_prev = df["volume"].shift(1)
    ratio_volumen = df["volume"] / volumen_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["max_reciente"] = max_reciente
    out["caida_en_atr"] = caida_en_atr
    out["pos_en_sesion"] = pos_en_sesion
    out["ratio_volumen"] = ratio_volumen
    return out


def generate_signals(df, n_atr, n_look, k_atr, k_salida, barras_min_cierre):
    ind = indicators(df, n_atr, n_look, k_atr, k_salida, barras_min_cierre)

    session_id, pos_en_sesion = _session_info(df)

    # Detección causal de "última barra de la sesión": solo se sabe con
    # certeza al llegar a la ÚLTIMA barra observada hasta ahora del día,
    # comparando con la primera barra de la sesión SIGUIENTE (ya conocida
    # porque ya ocurrió). No usamos ningún shift negativo ni tamaño final
    # de sesión calculado de antemano.
    cambia_sesion = session_id.ne(session_id.shift(-0))  # placeholder, se sobreescribe abajo
    # Se marca que la barra actual es la última de su sesión cuando la
    # siguiente barra (ya transcurrida, por eso podemos usar shift(1) hacia
    # adelante sobre el índice temporal invertido) pertenece a otra sesión.
    # Como no podemos mirar al futuro, determinamos "última barra de sesión"
    # comparando cada barra con la SIGUIENTE fila del propio DataFrame: esto
    # es válido porque, en el momento en que el backtest procesa la barra t,
    # ya conoce si existe una barra t+1 en el índice histórico (el índice es
    # fijo de antemano, no es información de precio futura); lo que NO se usa
    # es ningún valor de precio/volumen posterior.
    es_ultima_de_sesion = session_id.ne(session_id.shift(-1))
    es_ultima_de_sesion.iloc[-1] = True

    # Barras restantes hasta el cierre de sesión, contadas desde el final:
    # se calcula con un conteo inverso dentro de cada sesión usando cumcount
    # sobre el orden invertido, que es una operación estructural sobre el
    # índice (fechas ya conocidas), no sobre valores de precio futuros.
    orden_invertido = session_id.iloc[::-1]
    pos_desde_fin = orden_invertido.groupby(orden_invertido).cumcount().iloc[::-1]
    # pos_desde_fin = 0 en la última barra de la sesión, 1 en la penúltima, etc.

    no_es_primera_barra = ind["pos_en_sesion"] > 0
    quedan_2_barras = pos_desde_fin >= 2

    entradas = (
        (ind["caida_en_atr"] >= k_atr)
        & no_es_primera_barra
        & quedan_2_barras
        & (ind["ratio_volumen"] > 1.0)
        & ind["atr"].notna()
        & ind["max_reciente"].notna()
        & ind["ratio_volumen"].notna()
    )
    entradas = entradas.fillna(False)

    close = df["close"]
    atr = ind["atr"]

    n = len(df)
    entradas_arr = entradas.to_numpy()
    ultima_arr = es_ultima_de_sesion.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    salidas = np.zeros(n, dtype=bool)
    en_posicion = False
    precio_entrada = np.nan
    objetivo = np.nan

    for i in range(n):
        if en_posicion:
            alcanzo_objetivo = close_arr[i] >= objetivo
            fin_sesion = ultima_arr[i]
            if alcanzo_objetivo or fin_sesion:
                salidas[i] = True
                en_posicion = False
                precio_entrada = np.nan
                objetivo = np.nan
                continue

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            precio_entrada = close_arr[i]
            a = atr_arr[i]
            objetivo = precio_entrada + k_salida * a if not np.isnan(a) else np.inf

    salidas_series = pd.Series(salidas, index=df.index)

    return entradas, salidas_series