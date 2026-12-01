import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 16, "int"),
    "umbral_ret": (0.0, 1.5, "float"),
    "hold_bars": (2, 20, "int"),
    "dia1": (0, 4, "int"),
    "dia2": (0, 4, "int"),
}


def _week_cum_return(df):
    # Retorno acumulado desde el cierre del viernes anterior, calculado
    # solo con barras cerradas (shift(1) elimina cualquier uso de la barra actual).
    close_prev = df["close"].shift(1)
    iso_year = df.index.isocalendar().year
    iso_week = df.index.isocalendar().week
    week_id = iso_year.astype(str) + "_" + iso_week.astype(str)
    week_id = pd.Series(week_id.values, index=df.index)

    # Primer close_prev disponible de cada semana (referencia de "viernes anterior"
    # aproximada por el primer dato cerrado visible dentro de la ventana de la semana).
    first_close_prev = close_prev.groupby(week_id).transform("first")

    cum_ret = (close_prev - first_close_prev) / first_close_prev * 100.0
    return cum_ret


def indicators(df, hora_entrada, umbral_ret, hold_bars, dia1, dia2):
    out = pd.DataFrame(index=df.index)
    out["hora"] = df.index.hour
    out["dia_semana"] = df.index.dayofweek
    out["cum_ret_semanal"] = _week_cum_return(df)
    out["umbral_ret"] = umbral_ret
    out["hora_entrada"] = hora_entrada
    out["hold_bars"] = hold_bars
    out["dia1"] = dia1
    out["dia2"] = dia2
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, dia1, dia2):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, dia1, dia2)

    dias_validos = ind["dia_semana"].isin([dia1, dia2])
    hora_valida = ind["hora"] == hora_entrada
    condicion_ret = ind["cum_ret_semanal"] < -umbral_ret

    entries = dias_validos & hora_valida & condicion_ret
    entries = entries.fillna(False)

    exit_idx = entries.to_numpy().nonzero()[0] + hold_bars
    exit_idx = exit_idx[exit_idx < len(df)]

    exits = pd.Series(False, index=df.index)
    exits.iloc[exit_idx] = True

    return entries, exits