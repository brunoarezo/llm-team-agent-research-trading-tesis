import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima overnight en AMZN: se compra en el cierre de la última barra de la
# sesión regular y se vende en el cierre de la (1ª o 2ª) barra de la sesión
# siguiente. Como el dataframe solo contiene barras de sesión regular (sin
# huecos intradía operables), la barra inmediatamente posterior a la última
# barra de un día es, por construcción, la primera barra del día siguiente:
# por eso basta un desplazamiento POSICIONAL positivo (hacia adelante) sobre
# la señal de entrada para fijar la salida, sin usar información futura.
#
# La "última barra de la sesión" se identifica por la hora de la propia
# barra (columna derivada del índice de la barra actual, dato disponible en
# el instante en que esa barra cierra: no es información posterior). Se deja
# como parámetro ajustable porque la convención horaria puede variar según
# la fuente de datos.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_cierre": (9, 16, "int"),    # hora (según el índice) de la barra de cierre de sesión
    "hold_bars": (1, 2, "int"),       # nº de barras que se mantiene la posición (1 o 2 según el guion)
    "vol_mult": (1.0, 4.0, "float"),  # múltiplo del rango medio previo que activa el filtro de dislocación
    "vol_n": (5, 30, "int"),          # nº de sesiones previas usadas para el rango medio
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df, hora_cierre, hold_bars, vol_mult, vol_n):
    tr = _true_range(df)
    # media del rango verdadero de las `vol_n` sesiones PREVIAS (excluye la barra actual)
    avg_tr = tr.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)
    tr_ratio = tr / avg_tr

    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    is_close_bar = (hour == float(hora_cierre)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["avg_true_range_prev"] = avg_tr
    out["tr_ratio"] = tr_ratio
    out["hour"] = hour
    out["is_close_bar"] = is_close_bar
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_cierre, hold_bars, vol_mult, vol_n):
    tr = _true_range(df)
    avg_tr = tr.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)
    tr_ratio = tr / avg_tr

    hour = pd.Series(df.index.hour, index=df.index).astype(float)
    is_close_bar = (hour == float(hora_cierre))

    # Filtro de dislocación: no entrar si el rango de la sesión que acaba
    # supera vol_mult veces la media de las vol_n sesiones previas.
    # Mientras no hay suficiente histórico (avg_tr es NaN) no se filtra nada.
    not_disloc = tr_ratio.le(vol_mult)
    not_disloc = not_disloc.where(avg_tr.notna(), other=True)

    entries = (is_close_bar & not_disloc).fillna(False)

    # La barra siguiente en el propio dataframe (solo hay barras de sesión)
    # es la primera barra de la sesión siguiente; hold_bars=2 mantiene una
    # barra más.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits