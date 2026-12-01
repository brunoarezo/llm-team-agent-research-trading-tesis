import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura_europea": (7, 10, "int"),
    "hora_entrada": (12, 17, "int"),
    "hora_cierre_europea": (17, 20, "int"),
    "umbral_debilidad": (-0.02, 0.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _bloques_por_dia(df, hora_apertura_europea, hora_entrada, hora_cierre_europea):
    """Construye, de forma causal, las series auxiliares por día de sesión:
    - open de la primera barra europea del día (propagado hacia adelante,
      nunca hacia atrás, dentro de cada día).
    - close de la barra inmediatamente anterior.
    - retorno de la mañana europea evaluado en la barra de entrada.
    Todo se apoya exclusivamente en barras ya cerradas: el open de apertura
    se toma de una barra anterior en el tiempo dentro del mismo día y se
    arrastra con ffill (nunca bfill), y el close usado es el de la barra
    previa (shift(1)).
    """
    fechas = pd.Series(df.index.date, index=df.index)
    horas = pd.Series(df.index.hour, index=df.index)

    es_apertura = horas == hora_apertura_europea
    open_en_apertura = df["open"].where(es_apertura)
    # ffill dentro de cada día: solo propaga valores pasados hacia el
    # futuro dentro del mismo día, nunca al revés -> no hay fuga de datos.
    open_apertura_dia = open_en_apertura.groupby(fechas).ffill()

    close_anterior = df["close"].shift(1)

    ret_manana = close_anterior / open_apertura_dia - 1.0

    return fechas, horas, open_apertura_dia, close_anterior, ret_manana


def indicators(df, hora_apertura_europea, hora_entrada, hora_cierre_europea,
                umbral_debilidad, hold_bars):
    fechas, horas, open_apertura_dia, close_anterior, ret_manana = _bloques_por_dia(
        df, hora_apertura_europea, hora_entrada, hora_cierre_europea
    )

    es_ventana_entrada = (horas == hora_entrada).astype(int)
    es_ventana_cierre = (horas >= hora_cierre_europea).astype(int)

    out = pd.DataFrame(index=df.index)
    out["hora"] = horas.astype(float)
    out["open_apertura_dia"] = open_apertura_dia
    out["close_barra_anterior"] = close_anterior
    out["ret_manana"] = ret_manana
    out["es_ventana_entrada"] = es_ventana_entrada
    out["es_ventana_cierre"] = es_ventana_cierre
    return out


def generate_signals(df, hora_apertura_europea, hora_entrada, hora_cierre_europea,
                      umbral_debilidad, hold_bars):
    fechas, horas, open_apertura_dia, close_anterior, ret_manana = _bloques_por_dia(
        df, hora_apertura_europea, hora_entrada, hora_cierre_europea
    )

    en_ventana_entrada = horas == hora_entrada
    mañana_valida = open_apertura_dia.notna() & ret_manana.notna()
    mañana_debil = ret_manana < umbral_debilidad

    entries = en_ventana_entrada & mañana_valida & mañana_debil
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de cada entrada.
    salida_por_tiempo = entries.shift(hold_bars)
    salida_por_tiempo = salida_por_tiempo.fillna(False).astype(bool)

    # Salida forzada al llegar a la última franja de la sesión europea,
    # para no mantener la posición de un día para otro.
    salida_por_cierre_sesion = horas >= hora_cierre_europea

    exits = salida_por_tiempo | salida_por_cierre_sesion
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits