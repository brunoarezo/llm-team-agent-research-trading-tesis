import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "barras_apertura": (1, 3, "int"),
    "barra_entrada": (3, 5, "int"),
    "k_umbral": (0.3, 2.5, "float"),
    "hold_max": (2, 6, "int"),
}


def _sesion_info(df):
    fecha = df.index.normalize()
    pos_en_sesion = df.groupby(fecha).cumcount() if hasattr(df.groupby(fecha), "cumcount") else None
    return fecha


def _posicion_en_dia(df):
    fecha = df.index.normalize()
    grp = pd.Series(np.arange(len(df)), index=df.index).groupby(fecha)
    pos = grp.transform(lambda s: np.arange(len(s)))
    return pd.Series(pos.values, index=df.index), fecha


def indicators(df, barras_apertura, barra_entrada, k_umbral, hold_max):
    pos, fecha = _posicion_en_dia(df)

    open_ = df["open"]
    close_ = df["close"]

    # retorno de apertura: desde open de la barra 0 (primera del día) hasta close
    # de la barra (barras_apertura - 1), medido en la posición barra_entrada-1
    # (0-indexada), siempre barras ya cerradas antes de la entrada.
    idx_fin_apertura = barras_apertura - 1  # posición 0-indexada de última barra de apertura
    idx_entrada = barra_entrada - 1  # posición 0-indexada de la barra de entrada

    n = len(df)
    ret_apertura = pd.Series(np.nan, index=df.index)

    # Para cada sesión, calculamos el open de la barra inicial y el close de
    # la barra idx_fin_apertura, y lo asignamos a la barra de entrada.
    fecha_arr = fecha.values
    pos_arr = pos.values
    open_arr = open_.values
    close_arr = close_.values

    # Mapear por grupo de fecha usando pandas groupby para evitar loops lentos
    tmp = pd.DataFrame({
        "fecha": fecha_arr,
        "pos": pos_arr,
        "open": open_arr,
        "close": close_arr,
    }, index=df.index)

    # open de la primera barra de la sesión (pos == 0)
    open_inicio = tmp[tmp["pos"] == 0].set_index("fecha")["open"]
    # close de la barra en pos == idx_fin_apertura
    close_fin_apertura = tmp[tmp["pos"] == idx_fin_apertura].set_index("fecha")["close"]

    ret_por_sesion = (close_fin_apertura - open_inicio) / open_inicio
    ret_por_sesion.name = "ret_apertura_sesion"

    # Asignamos ese valor (ya conocido y cerrado) a la barra de entrada de cada sesión.
    fecha_to_ret = ret_por_sesion.to_dict()
    ret_apertura_en_entrada = tmp["fecha"].map(fecha_to_ret)
    ret_apertura_en_entrada.index = df.index

    # Solo es válido (no-NaN efectivo) en la barra exacta de entrada y solo si
    # idx_fin_apertura < idx_entrada (apertura ya cerrada antes de entrar).
    es_barra_entrada = (tmp["pos"] == idx_entrada)
    ret_apertura_final = ret_apertura_en_entrada.where(es_barra_entrada)

    # Serie por-sesión indexada por fecha de sesión, para calcular rolling std
    # de 60 sesiones sin usar información futura: solo sesiones anteriores.
    ret_sesion_sorted = ret_por_sesion.sort_index()
    std_rolling = ret_sesion_sorted.rolling(window=60, min_periods=20).std().shift(1)
    # shift(1): la std de las 60 sesiones previas a la actual, sin incluir la
    # sesión actual (evita look-ahead dentro del propio día).
    std_dict = std_rolling.to_dict()
    std_en_barra = tmp["fecha"].map(std_dict)
    std_en_barra.index = df.index
    std_apertura_final = std_en_barra.where(es_barra_entrada)

    out = pd.DataFrame(index=df.index)
    out["pos_en_sesion"] = pos.values
    out["ret_apertura"] = ret_apertura_final
    out["std_ret_apertura_60s"] = std_apertura_final
    out["umbral_abs"] = k_umbral * out["std_ret_apertura_60s"]
    out["es_barra_entrada"] = es_barra_entrada.values

    return out


def generate_signals(df, barras_apertura, barra_entrada, k_umbral, hold_max):
    ind = indicators(df, barras_apertura, barra_entrada, k_umbral, hold_max)
    pos, fecha = _posicion_en_dia(df)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret_apertura = ind["ret_apertura"].values
    umbral_abs = ind["umbral_abs"].values
    es_entrada_barra = ind["es_barra_entrada"].values

    cond_entrada = (
        es_entrada_barra
        & ~np.isnan(ret_apertura)
        & ~np.isnan(umbral_abs)
        & (ret_apertura < 0)
        & (np.abs(ret_apertura) > umbral_abs)
    )
    entries.iloc[:] = cond_entrada

    # última barra de cada sesión (fin natural del día)
    fecha_arr = fecha.values
    es_ultima_barra = pd.Series(fecha_arr, index=df.index).groupby(fecha_arr).transform(
        lambda s: np.arange(len(s)) == (len(s) - 1)
    )
    es_ultima_barra = pd.Series(es_ultima_barra.values, index=df.index)

    fecha_actual_de_cada_fila = fecha_arr

    idx_list = np.arange(n)
    entry_positions = idx_list[cond_entrada]

    for ep in entry_positions:
        fecha_entrada = fecha_actual_de_cada_fila[ep]
        # buscamos la salida: lo que ocurra primero entre hold_max barras
        # después, o la última barra de la misma sesión.
        limite_hold = ep + hold_max
        j = ep
        salida_idx = None
        while j < n - 1:
            j += 1
            if fecha_actual_de_cada_fila[j] != fecha_entrada:
                # cambiamos de sesión: la salida debió ocurrir en la barra
                # anterior (última de la sesión de entrada)
                salida_idx = j - 1
                break
            if es_ultima_barra.iloc[j] or j >= limite_hold:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = n - 1
        exits.iloc[salida_idx] = True

    return entries, exits