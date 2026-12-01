import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Estrategia: compra en el tramo final de la sesión de contado de Tokio
# (flujo de rebalanceo de fondos de pensión / ETFs domésticos a precio de
# cierre), en días martes-miércoles-jueves, condicionada a que la sesión
# venga plana/débil. Salida al final de la sesión o por stop de ATR.
#
# Todo el cálculo usa exclusivamente información ya conocida en la barra
# actual (o anterior): la hora de reloj de cada barra (fija, no depende de
# cuántas barras existan ese día), el primer precio de apertura del día
# (ya ocurrido) y el cierre de la barra previa. No se cuenta el número de
# barras restantes del día a partir de datos futuros.
# ---------------------------------------------------------------------------

# Horas de reloj (hora local del índice, asumidas fijas del calendario de
# la Bolsa de Tokio): la sesión de contado cierra a las 15:00, por lo que la
# última barra horaria de la sesión es la que ABRE a las 14:00.
CIERRE_HORA = 15
ULTIMA_BARRA_HORA = CIERRE_HORA - 1  # 14:00

PARAM_SPACE = {
    "n_barras": (1, 6, "int"),        # barras (horas) antes del cierre en que se busca entrar
    "umbral_ret": (-0.03, 0.03, "float"),  # retorno intradía máximo permitido para entrar
    "k_stop": (0.5, 4.0, "float"),    # múltiplo de ATR para el stop
    "vent_atr": (5, 30, "int"),       # ventana del ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_barras, umbral_ret, k_stop, vent_atr):
    idx = df.index
    hora = idx.hour
    dia_semana = idx.dayofweek  # lunes=0 ... domingo=6
    fecha = idx.date

    # Hora de entrada objetivo (fija por reloj, no depende de barras futuras)
    hora_entrada = CIERRE_HORA - n_barras

    # Apertura de la sesión del día en curso: primer 'open' del mismo día.
    # transform('first') solo usa barras del mismo día que ya ocurrieron
    # (la primera barra del día siempre es <= la barra actual), no futuras.
    grp = pd.Series(fecha, index=idx)
    open_sesion = df.groupby(grp)["open"].transform("first")

    # Retorno acumulado de la sesión hasta la barra anterior (evita usar el
    # close de la barra actual, que aún no se conoce al decidir la entrada).
    close_prev = df["close"].shift(1)
    ret_sesion = close_prev / open_sesion - 1.0

    # ATR causal (solo barras pasadas/actual)
    tr = _true_range(df)
    atr = tr.rolling(window=int(vent_atr), min_periods=int(vent_atr)).mean()

    out = pd.DataFrame(index=idx)
    out["hora"] = hora
    out["dia_semana"] = dia_semana
    out["hora_entrada_objetivo"] = hora_entrada
    out["ultima_barra_hora"] = ULTIMA_BARRA_HORA
    out["open_sesion"] = open_sesion
    out["ret_sesion"] = ret_sesion
    out["atr"] = atr
    return out


def generate_signals(df, n_barras, umbral_ret, k_stop, vent_atr):
    ind = indicators(df, n_barras, umbral_ret, k_stop, vent_atr)

    hora_entrada = CIERRE_HORA - n_barras
    dias_validos = ind["dia_semana"].isin([1, 2, 3])  # martes, miércoles, jueves

    entries = (
        dias_validos
        & (ind["hora"] == hora_entrada)
        & (ind["ret_sesion"] < umbral_ret)
        & ind["atr"].notna()
        & ind["ret_sesion"].notna()
    )
    entries = entries.fillna(False)

    # Salida por horario: última barra de la sesión de contado (14:00),
    # calculada por reloj fijo, no por conteo de barras futuras del día.
    salida_horario = ind["hora"] == ULTIMA_BARRA_HORA

    # Salida por stop de ATR: se calcula el precio de entrada vigente
    # (forward-fill de las entradas) y se compara contra el precio actual.
    precio_entrada = df["close"].where(entries).ffill()
    atr_en_entrada = ind["atr"].where(entries).ffill()
    nivel_stop = precio_entrada - k_stop * atr_en_entrada
    salida_stop = df["close"] < nivel_stop

    exits = (salida_horario | salida_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits