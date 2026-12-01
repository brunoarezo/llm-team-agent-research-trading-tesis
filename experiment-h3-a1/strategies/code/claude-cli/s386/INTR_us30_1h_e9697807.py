import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 15, "int"),
    "umbral_ret": (-0.01, 0.01, "float"),
    "hold_bars": (1, 2, "int"),
    "hora_cierre_sesion": (15, 16, "int"),
    "hora_apertura_sesion": (9, 10, "int"),
}


def _session_return_hasta_barra_anterior(df, hora_apertura_sesion, hora_cierre_sesion):
    hora = df.index.hour
    fecha = df.index.normalize()

    # Apertura de la sesión regular del día de cada barra (ya conocida de antemano)
    apertura_sesion = df["open"].where(hora == hora_apertura_sesion)
    apertura_sesion_dia = apertura_sesion.groupby(fecha).transform(
        lambda s: s.ffill()
    )

    # Retorno acumulado desde la apertura hasta el cierre de la barra ANTERIOR
    close_prev = df["close"].shift(1)
    fecha_prev = fecha  # misma fecha de calendario que la barra actual (barra anterior intradía)
    ret_acum = (close_prev - apertura_sesion_dia) / apertura_sesion_dia

    # Evitar mezclar con el día anterior: solo válido si la barra anterior
    # pertenece al mismo día que la barra actual.
    mismo_dia_que_anterior = fecha == fecha.to_series(index=df.index).shift(1).values
    ret_acum = ret_acum.where(mismo_dia_que_anterior)

    return ret_acum


def indicators(df, hora_entrada, umbral_ret, hold_bars, hora_cierre_sesion, hora_apertura_sesion):
    hora = pd.Series(df.index.hour, index=df.index)
    fecha = df.index.normalize()

    ret_acum_sesion = _session_return_hasta_barra_anterior(
        df, hora_apertura_sesion, hora_cierre_sesion
    )

    # Última barra horaria de la sesión regular (para la salida)
    ultima_hora_sesion = hora_cierre_sesion - 1

    out = pd.DataFrame(index=df.index)
    out["hora"] = hora
    out["ret_acum_sesion_prev"] = ret_acum_sesion
    out["es_hora_entrada"] = (hora == hora_entrada).astype(int)
    out["es_ultima_barra_sesion"] = (hora == ultima_hora_sesion).astype(int)
    out["dia_debil"] = (ret_acum_sesion < umbral_ret).astype(int)

    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, hora_cierre_sesion, hora_apertura_sesion):
    ind = indicators(
        df,
        hora_entrada=hora_entrada,
        umbral_ret=umbral_ret,
        hold_bars=hold_bars,
        hora_cierre_sesion=hora_cierre_sesion,
        hora_apertura_sesion=hora_apertura_sesion,
    )

    hora = ind["hora"]
    ret_acum_sesion_prev = ind["ret_acum_sesion_prev"]

    es_hora_entrada = hora == hora_entrada
    dia_debil = ret_acum_sesion_prev < umbral_ret
    ret_valido = ret_acum_sesion_prev.notna()

    entries = (es_hora_entrada & dia_debil & ret_valido).fillna(False)

    # Salida: hold_bars barras después de la entrada (sin overnight),
    # alineada con el cierre de la última barra regular de la sesión.
    ultima_hora_sesion = hora_cierre_sesion - 1
    salida_por_hold = pd.Series(False, index=df.index)
    if hold_bars > 0:
        salida_por_hold = entries.shift(hold_bars).fillna(False)

    salida_fin_sesion = (hora == ultima_hora_sesion)

    exits = (salida_por_hold | salida_fin_sesion).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits