import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_dias": (10, 70, "int"),
    "c_entrada": (0.5, 3.0, "float"),
    "g_salida": (0.5, 3.0, "float"),
}


def _r_asia_por_dia(df):
    """
    Para cada día calendario calcula el retorno acumulado de la ventana
    asiática (barras horarias con hora UTC en [0,5], es decir 00:00-06:00
    UTC, ventana cerrada) y lo devuelve repetido en todas las barras de ese
    día. Solo usa el open de la primera barra de la ventana y el close de
    la última: nada posterior a las 06:00 UTC de ese mismo día.
    """
    idx = df.index
    dias = idx.normalize()
    horas = idx.hour

    en_ventana = (horas >= 0) & (horas <= 5)

    open_ventana = df["open"].where(en_ventana)
    close_ventana = df["close"].where(en_ventana)

    primer_open = open_ventana.groupby(dias).transform("first")
    ultimo_close = close_ventana.groupby(dias).transform("last")

    r_asia_dia = (ultimo_close - primer_open) / primer_open
    return r_asia_dia, dias, horas


def _volatilidad_r_asia(r_asia_dia, dias, m_dias):
    """
    Desviación típica de r_asia sobre los M días previos CERRADOS (se
    excluye el día en curso mediante shift(1) sobre la serie diaria).
    """
    r_asia_serie = r_asia_dia.groupby(dias).first()
    v_serie = r_asia_serie.rolling(m_dias, min_periods=m_dias).std().shift(1)
    v_por_bar = dias.map(v_serie)
    v = pd.Series(v_por_bar.values, index=r_asia_dia.index)
    return v


def indicators(df, m_dias, c_entrada, g_salida):
    r_asia_dia, dias, horas = _r_asia_por_dia(df)
    v = _volatilidad_r_asia(r_asia_dia, dias, m_dias)

    r_asia_disponible = horas >= 7
    r_asia_val = r_asia_dia.where(r_asia_disponible)

    out = pd.DataFrame(index=df.index)
    out["r_asia"] = r_asia_val
    out["v"] = v
    out["umbral_entrada"] = -c_entrada * v
    out["umbral_take_profit"] = g_salida * v
    out["umbral_stop_loss"] = -g_salida * v
    return out


def generate_signals(df, m_dias, c_entrada, g_salida):
    r_asia_dia, dias, horas = _r_asia_por_dia(df)
    v = _volatilidad_r_asia(r_asia_dia, dias, m_dias)

    r_asia_disponible = horas >= 7
    r_asia_val = r_asia_dia.where(r_asia_disponible)

    cond_entrada = (r_asia_val < -c_entrada * v) & v.notna()
    cond_entrada = cond_entrada.fillna(False)

    entradas = pd.Series(False, index=df.index)
    entradas[(horas == 12) & cond_entrada] = True

    salidas = pd.Series(False, index=df.index)
    close = df["close"].values
    v_vals = v.values
    horas_vals = horas.values
    entradas_vals = entradas.values

    en_posicion = False
    precio_entrada = np.nan
    v_actual = np.nan

    n = len(df)
    for i in range(n):
        h = horas_vals[i]
        if en_posicion:
            ret = (close[i] - precio_entrada) / precio_entrada
            forzado = h >= 20
            take_profit = ret >= g_salida * v_actual
            stop_loss = ret <= -g_salida * v_actual
            if forzado or take_profit or stop_loss:
                salidas.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                v_actual = np.nan

        if (not en_posicion) and entradas_vals[i]:
            en_posicion = True
            precio_entrada = close[i]
            v_actual = v_vals[i]

    return entradas, salidas