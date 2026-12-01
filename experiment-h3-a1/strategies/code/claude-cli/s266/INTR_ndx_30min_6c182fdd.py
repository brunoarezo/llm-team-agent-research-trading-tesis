import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (13, 17, "int"),
    "hold_bars": (1, 6, "int"),
    "umbral_exceso": (0.3, 3.0, "float"),
    "dias_inicio": (1, 3, "int"),
    "dias_fin": (2, 4, "int"),
}


def _session_open_close_return(df):
    # Retorno intradía desde el cierre de la barra de apertura americana
    # (13:30 UTC aprox, primera barra de la sesión) hasta el cierre de
    # cada barra posterior, dentro del mismo día.
    dias = df.index.normalize()
    horas = df.index.hour + df.index.minute / 60.0

    # Hora de apertura americana: la primera barra observada en el set de horas
    # que aparecen antes o igual a las 14:00 (mercado abre 13:30 UTC / 9:30 ET)
    apertura_close = pd.Series(np.nan, index=df.index)

    grp = pd.Series(df["close"].values, index=df.index).groupby(dias)
    primer_close_por_dia = grp.transform("first")

    ret = (df["close"] / primer_close_por_dia) - 1.0
    return ret


def indicators(df, hora_entrada, hold_bars, umbral_exceso, dias_inicio, dias_fin):
    horas = df.index.hour
    dow = df.index.dayofweek  # lunes=0 ... viernes=4

    ret_desde_apertura = _session_open_close_return(df)

    out = pd.DataFrame(index=df.index)
    out["hora"] = horas
    out["dow"] = dow
    out["ret_desde_apertura"] = ret_desde_apertura
    out["dia_central"] = ((dow >= dias_inicio) & (dow <= dias_fin)).astype(int)
    out["hora_objetivo"] = (horas == hora_entrada).astype(int)
    out["dentro_umbral"] = (ret_desde_apertura.abs() <= umbral_exceso / 100.0).astype(int)
    return out


def generate_signals(df, hora_entrada, hold_bars, umbral_exceso, dias_inicio, dias_fin):
    ind = indicators(df, hora_entrada, hold_bars, umbral_exceso, dias_inicio, dias_fin)

    dias = df.index.normalize()

    es_hora_objetivo = ind["hora"] == hora_entrada
    es_dia_central = (ind["dow"] >= dias_inicio) & (ind["dow"] <= dias_fin)
    no_excedido = ind["ret_desde_apertura"].abs() <= (umbral_exceso / 100.0)

    entries = es_hora_objetivo & es_dia_central & no_excedido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_pos = np.flatnonzero(entries.values)
    dias_arr = dias.values

    for i in idx_pos:
        dia_actual = dias_arr[i]
        # última barra de la sesión: última barra observada ese mismo día
        j_fin_sesion = i
        k = i
        while k < n and dias_arr[k] == dia_actual:
            j_fin_sesion = k
            k += 1

        j_salida = min(i + hold_bars, j_fin_sesion)
        exits.iloc[j_salida] = True

    return entries, exits