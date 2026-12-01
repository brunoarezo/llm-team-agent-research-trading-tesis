import pandas as pd
import numpy as np

PARAM_SPACE = {
    "friday_hour": (10, 22, "int"),      # hora (según índice) a partir de la cual se busca el cierre del viernes
    "umbral_ret": (-2.0, 2.0, "float"),  # umbral de retorno % del viernes; valores altos equivalen a "sin filtro"
    "hold_bars": (1, 10, "int"),         # barras 4h que se mantiene la posición tras la entrada
}


def indicators(df, friday_hour, umbral_ret, hold_bars):
    idx = df.index
    weekday = idx.weekday  # lunes=0 ... viernes=4, domingo=6
    hour = idx.hour
    day_key = idx.normalize()  # fecha (sin hora) de cada barra -> agrupador por día

    # Open de la primera barra del día: se conoce desde el inicio de ese día,
    # nunca mira barras futuras (para cualquier fila, su 'first' es la barra
    # más temprana de su propio día, que ya ocurrió).
    day_open = df.groupby(day_key)["open"].transform("first")

    # Retorno acumulado del día evaluado barra a barra con el close YA CERRADO
    # de la barra actual (no el close final del día).
    day_ret_pct = (df["close"] - day_open) / day_open * 100.0

    is_friday = pd.Series(weekday == 4, index=idx)
    late_hour = pd.Series(hour >= friday_hour, index=idx)
    friday_late = is_friday & late_hour

    # Se marca únicamente la PRIMERA barra del viernes que alcanza la hora de
    # corte (aprox. el tramo final de la sesión). El conteo acumulado dentro
    # del día solo usa barras ya vistas (cumsum de izquierda a derecha), por
    # lo que en el momento de evaluar la barra actual nunca se necesita
    # información de barras posteriores.
    friday_late_count = friday_late.groupby(day_key).cumsum()
    friday_trigger = friday_late & (friday_late_count == 1)

    # Retorno del viernes SOLO visible en la barra gatillo, calculado con el
    # close de esa misma barra (ya cerrada) contra el open del propio día.
    friday_ret_pct = day_ret_pct.where(friday_trigger)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday.astype(float)
    out["day_open"] = day_open
    out["day_ret_pct"] = day_ret_pct
    out["friday_trigger"] = friday_trigger.astype(float)
    out["friday_ret_pct"] = friday_ret_pct
    out["umbral_ret"] = float(umbral_ret)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, friday_hour, umbral_ret, hold_bars):
    ind = indicators(df, friday_hour=friday_hour, umbral_ret=umbral_ret, hold_bars=hold_bars)

    friday_trigger = ind["friday_trigger"] > 0.5
    # Condición de debilidad: el retorno acumulado del viernes (hasta la barra
    # gatillo, ya cerrada) por debajo del umbral. Con umbral_ret alto (cercano
    # al extremo positivo del rango) la condición se vuelve prácticamente
    # siempre verdadera, lo que equivale a "entrar todos los viernes" sin
    # necesitar un interruptor aparte; con umbral_ret negativo el filtro se
    # vuelve más exigente.
    weak = ind["day_ret_pct"] < umbral_ret

    entries = (friday_trigger & weak).fillna(False).astype(bool)

    # Salida hold_bars barras después de la entrada. shift(hold_bars) con
    # desplazamiento positivo solo trae información pasada hacia adelante en
    # el tiempo, nunca mira barras futuras.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits