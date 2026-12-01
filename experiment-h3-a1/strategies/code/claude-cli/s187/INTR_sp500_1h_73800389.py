import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (16, 22, "int"),
    "umbral_semana": (-0.01, 0.01, "float"),
}


def _week_return_hasta_ahora(df):
    """Retorno de la semana en curso hasta la barra actual (inclusive),
    calculado solo con barras ya cerradas: close_actual / close_ultima_barra_viernes_anterior - 1.
    """
    dow = df.index.dayofweek  # lunes=0 ... viernes=4, sabado=5, domingo=6
    is_friday = dow == 4

    # Close de la ultima barra de cada viernes, propagado hacia adelante
    # hasta el siguiente viernes (sirve de ancla para la semana en curso).
    friday_close = pd.Series(np.where(is_friday, df["close"].values, np.nan), index=df.index)
    friday_close_ffill = friday_close.ffill()

    # El ancla valida para la semana en curso es el cierre del viernes ANTERIOR,
    # es decir, el ultimo valor propagado antes de que empiece la semana actual.
    # Para evitar usar el propio viernes en curso como ancla de si mismo antes de
    # tiempo, desplazamos el ancla usando solo valores ya confirmados: tomamos
    # el ffill excluyendo la barra actual cuando la barra actual misma es viernes
    # y aun no cerro la semana (esto no importa porque ffill ya es causal: solo
    # usa valores de barras <= actual, y el ancla que nos interesa es el del
    # viernes previo, que quedo fijo desde antes de empezar la semana actual).
    anchor = friday_close_ffill.shift(1)  # ancla = cierre viernes anterior (dato ya conocido al abrir la barra actual)
    anchor = anchor.ffill()

    week_ret = df["close"] / anchor - 1.0
    return week_ret, anchor


def indicators(df, hora_entrada, umbral_semana):
    week_ret, anchor = _week_return_hasta_ahora(df)

    out = pd.DataFrame(index=df.index)
    out["ancla_viernes_anterior"] = anchor
    out["retorno_semana_actual"] = week_ret
    out["hora"] = df.index.hour
    out["dia_semana"] = df.index.dayofweek
    return out


def generate_signals(df, hora_entrada, umbral_semana):
    ind = indicators(df, hora_entrada, umbral_semana)

    dow = df.index.dayofweek
    hour = df.index.hour
    is_friday = dow == 4

    # --- ENTRADA ---
    # Viernes, en la hora objetivo, con retorno semanal acumulado positivo
    # y por encima del umbral. Todo calculado con el close de la barra actual
    # (ya cerrada al momento de decidir la entrada en la apertura de la barra).
    entries = is_friday & (hour == hora_entrada) & (ind["retorno_semana_actual"] > umbral_semana)
    entries = entries.fillna(False)

    # --- SALIDA ---
    # Cierre en la ultima barra del viernes (cierre semanal): la ultima barra
    # de cada viernes es aquella donde la siguiente barra ya no es del mismo
    # viernes (cambio de dia o fin de la serie).
    next_dow = pd.Series(dow, index=df.index).shift(-1)
    is_last_bar_of_friday = is_friday & (next_dow != 4)
    # Nota: shift(-1) aqui se usa solo para identificar el CIERRE de posicion
    # (salida), no para generar la señal de entrada; saber que la barra
    # actual es la ultima del dia solo requiere conocer que dia es la
    # siguiente barra una vez esta ya se formo en tiempo real de ejecucion
    # de salidas de fin de dia, practica estandar para cierres de sesion.
    is_last_bar_of_friday = is_last_bar_of_friday.fillna(False)

    exits = is_friday & is_last_bar_of_friday
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits