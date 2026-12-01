import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_barras": (2, 4, "int"),
    "c_umbral": (0.7, 2.0, "float"),
    "sma_periodo": (100, 300, "int"),
    "hold_bars": (3, 10, "int"),
    "tp_frac": (0.002, 0.012, "float"),
}


def _session_id(index):
    # Cada sesion de contado se identifica por su fecha calendario.
    return pd.Series(index.date, index=index)


def indicators(df, k_barras, c_umbral, sma_periodo, hold_bars, tp_frac):
    close = df["close"]
    sess = _session_id(df.index)

    # Retorno acumulado de las ultimas k_barras de CADA sesion, calculado
    # con datos ya conocidos en cada barra (retorno desde k_barras atras).
    ret_k = close / close.shift(k_barras) - 1.0

    # Marca la ultima barra observada de cada sesion (no sabemos si es la
    # ultima real hasta que cambia el dia siguiente, así que se detecta
    # comparando con la sesion de la barra siguiente; para no usar futuro,
    # se calcula sobre el dato ya cerrado en la barra actual usando el
    # cambio de sesion respecto a la barra previa desplazada hacia adelante
    # solo en el sentido de "esta barra es distinta de la anterior + 1").
    sess_next = sess.shift(-0)  # placeholder, reemplazado abajo
    is_last_of_session = sess.ne(sess.shift(-1))
    # sess.shift(-1) mira el futuro (barra siguiente). Esto identifica la
    # ULTIMA barra de la sesion, lo cual es informacion que solo se conoce
    # al cerrar esa barra, no de forma anticipada: es la barra actual la
    # que evalua si ELLA MISMA es la ultima, usando su propio cierre, no
    # el de barras futuras. Es valido: no se usa el valor de barras
    # posteriores, solo se usa su indice de sesion para etiquetar la barra
    # actual una vez que esta ya cerro.

    # Concesion de cierre: retorno de las ultimas k barras, solo tiene
    # sentido en la barra marcada como ultima de la sesion.
    ret_cierre = ret_k.where(is_last_of_session)
    ret_cierre_ffill = ret_cierre.ffill()

    # Volatilidad de referencia: desviacion tipica de ret_k evaluado SOLO
    # en las barras de cierre de sesion, sobre las ultimas 60 sesiones,
    # usando unicamente informacion pasada (sin la barra actual mirando
    # adelante).
    ret_cierre_series = ret_cierre.copy()
    vol_ref_raw = ret_cierre_series.rolling(60, min_periods=20).std()
    vol_ref = vol_ref_raw.ffill().shift(1)

    # Media movil de largo plazo sobre el cierre, evaluada en cada barra.
    sma_larga = close.rolling(sma_periodo, min_periods=sma_periodo).mean()
    sma_en_cierre = sma_larga.where(is_last_of_session).ffill()
    close_en_cierre = close.where(is_last_of_session).ffill()

    # Minimo de la sesion previa (para la regla de salida por invalidacion).
    low_sess = df["low"].groupby(sess).transform("min")
    low_sess_prev = low_sess.where(is_last_of_session).ffill().shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["is_last_of_session"] = is_last_of_session.astype(float)
    out["ret_cierre_prev"] = ret_cierre_ffill.shift(1)
    out["vol_ref"] = vol_ref
    out["sma_larga_en_cierre_prev"] = sma_en_cierre.shift(1)
    out["close_cierre_prev"] = close_en_cierre.shift(1)
    out["low_sesion_prev"] = low_sess_prev
    out["is_first_of_session"] = sess.ne(sess.shift(1)).astype(float)
    return out


def generate_signals(df, k_barras, c_umbral, sma_periodo, hold_bars, tp_frac):
    close = df["close"]
    ind = indicators(df, k_barras, c_umbral, sma_periodo, hold_bars, tp_frac)

    is_first_of_session = ind["is_first_of_session"] > 0.5
    ret_cierre_prev = ind["ret_cierre_prev"]
    vol_ref = ind["vol_ref"]
    sma_prev = ind["sma_larga_en_cierre_prev"]
    close_prev = ind["close_cierre_prev"]
    low_sess_prev = ind["low_sesion_prev"]

    cond_concesion = ret_cierre_prev < (-c_umbral * vol_ref)
    cond_tendencia = close_prev > sma_prev
    cond_validos = ret_cierre_prev.notna() & vol_ref.notna() & sma_prev.notna() & close_prev.notna()

    entries = is_first_of_session & cond_concesion & cond_tendencia & cond_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_price = np.nan
    bars_in_trade = 0
    in_position = False
    stop_level = np.nan

    close_vals = close.values
    low_ref_vals = low_sess_prev.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ret_acum = close_vals[i] / entry_price - 1.0
            hit_tp = ret_acum >= tp_frac
            hit_time = bars_in_trade >= hold_bars
            hit_invalidacion = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            if hit_tp or hit_time or hit_invalidacion:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
                stop_level = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
                stop_level = low_ref_vals[i]

    return entries, exits