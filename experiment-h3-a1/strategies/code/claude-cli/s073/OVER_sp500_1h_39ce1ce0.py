import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 22, "int"),
    "umbral_ret": (-0.02, 0.02, "float"),
    "max_hold_bars": (1, 12, "int"),
}


def indicators(df, hora_cierre, umbral_ret, max_hold_bars):
    # Día de sesión: función exclusiva del propio timestamp de la barra,
    # no requiere ver barras futuras.
    session_date = pd.Series(df.index.normalize(), index=df.index)

    # Apertura de la sesión en curso: el primer valor de cada grupo-día es,
    # por construcción, una barra que ya ocurrió (es la propia barra actual
    # si estamos en ella, o una barra anterior). transform("first") nunca
    # necesita mirar hacia adelante dentro del grupo.
    apertura_sesion = df.groupby(session_date)["open"].transform("first")

    # Retorno de la sesión evaluado con el close de LA BARRA ACTUAL (nunca
    # con el close final del día vía transform("last"), que sí sería futuro
    # para cualquier barra que no fuese realmente la última).
    ret_sesion_actual = df["close"] / apertura_sesion - 1.0

    # "hora_cierre" es un horario fijo de calendario (conocido de antemano,
    # no derivado de precios futuros): identifica la barra que se toma como
    # cierre de la sesión de contado.
    es_barra_cierre = pd.Series(
        (df.index.hour == hora_cierre).astype(float), index=df.index
    )

    # Primera barra de una sesión nueva: compara la fecha de la barra actual
    # con la de la barra ANTERIOR (shift(1), solo pasado).
    cambio_sesion = session_date.ne(session_date.shift(1))
    cambio_sesion.iloc[0] = True
    es_primera_barra_sesion = cambio_sesion.astype(float)

    out = pd.DataFrame(index=df.index)
    out["apertura_sesion"] = apertura_sesion
    out["ret_sesion_actual"] = ret_sesion_actual
    out["es_barra_cierre"] = es_barra_cierre
    out["es_primera_barra_sesion"] = es_primera_barra_sesion
    return out


def generate_signals(df, hora_cierre, umbral_ret, max_hold_bars):
    ind = indicators(df, hora_cierre, umbral_ret, max_hold_bars)

    es_barra_cierre = ind["es_barra_cierre"] > 0.5
    es_primera_barra_sesion = ind["es_primera_barra_sesion"] > 0.5

    # Entrada: solo en la barra-cierre fijada por calendario, y solo si el
    # retorno de la sesión hasta esa barra (ya conocido, es la barra actual)
    # es negativo o inferior al umbral.
    entries = es_barra_cierre & (ind["ret_sesion_actual"] <= umbral_ret)
    entries = entries.fillna(False)

    # Contador de barras en la operación abierta, construido solo con datos
    # pasados/actuales: cada entrada abre un nuevo "trade_id" (cumsum causal)
    # y cumcount numera las barras dentro de ese grupo en orden cronológico.
    trade_id = entries.cumsum()
    bar_in_trade = df.groupby(trade_id).cumcount()
    bar_in_trade = pd.Series(bar_in_trade.values, index=df.index)
    en_operacion = trade_id > 0

    exits_sesion = es_primera_barra_sesion & en_operacion
    exits_max_hold = (bar_in_trade >= max_hold_bars) & en_operacion

    exits = (exits_sesion | exits_max_hold) & ~entries
    exits = exits.fillna(False)

    return entries, exits