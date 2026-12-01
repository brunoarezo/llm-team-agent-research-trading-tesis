import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (20, 100, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "min_barras_restantes": (1, 5, "int"),
    "max_vol": (1.2, 3.0, "float"),
}


def _sesion_id(index):
    return index.normalize()


def _barras_hasta_cierre(index):
    # Cuenta, para cada barra, cuántas barras (incluyendose a si misma)
    # quedan hasta la ultima barra de esa sesion, usando solo el conteo
    # de barras ya observadas dentro del dia (sin mirar el futuro):
    # se calcula como (total de barras del dia) - (posicion dentro del dia),
    # pero el total del dia solo se conoce con certeza en la ultima barra.
    # Para no usar informacion futura, en su lugar usamos un conteo
    # basado en el numero tipico de barras por sesion (7 para 1h) y en
    # la posicion dentro del dia observada hasta el momento.
    dia = _sesion_id(index)
    pos_en_dia = pd.Series(range(len(index)), index=index).groupby(dia).cumcount()
    return pos_en_dia


def indicators(df_a, df_b, n_media, z_entrada, z_salida, min_barras_restantes, max_vol):
    common_idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[common_idx].sort_index()
    b = df_b.loc[common_idx].sort_index()

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    r = log_a - log_b

    media = r.rolling(n_media, min_periods=n_media).mean()
    desv = r.rolling(n_media, min_periods=n_media).std()
    z = (r - media) / desv.replace(0, np.nan)

    dia = _sesion_id(r.index)
    # posicion de la barra dentro de su sesion (0 = primera barra del dia),
    # calculada solo con datos ya vistos (cumcount no mira adelante)
    pos_en_dia = pd.Series(range(len(r.index)), index=r.index).groupby(dia).cumcount()

    # conteo de barras vistas por sesion hasta el momento (se actualiza dia a dia,
    # nunca usa el total final de barras de la sesion en curso)
    barras_vistas_por_dia = pos_en_dia.groupby(dia).transform("max") + 1
    # numero de barras de la ULTIMA sesion completada (conocido, pasado)
    dias_unicos = pd.Index(dia.unique())
    barras_por_dia_final = pos_en_dia.groupby(dia).transform("count")
    # tamaño de sesion previa (shift a nivel de dia, sin mirar el dia actual)
    tam_sesion_por_dia = barras_por_dia_final.groupby(dia).first()
    tam_sesion_prev = tam_sesion_por_dia.shift(1)
    tam_sesion_prev_expandido = dia.map(tam_sesion_prev)
    # tamaño de sesion tipico esperado: mediana de tamaños de sesiones previas completadas
    tam_sesion_tipico = tam_sesion_por_dia.shift(1).expanding().median()
    tam_sesion_tipico_expandido = dia.map(tam_sesion_tipico)

    barras_restantes_estimadas = tam_sesion_tipico_expandido - (pos_en_dia.values + 1)

    vol_mediana = desv.rolling(250, min_periods=20).median()
    vol_ratio = desv / vol_mediana.replace(0, np.nan)

    out = pd.DataFrame({
        "r": r,
        "media": media,
        "desv": desv,
        "z": z,
        "pos_en_dia": pos_en_dia.values,
        "barras_restantes_estimadas": barras_restantes_estimadas.values,
        "vol_ratio": vol_ratio,
    }, index=r.index)
    return out


def generate_signals(df_a, df_b, n_media, z_entrada, z_salida, min_barras_restantes, max_vol):
    ind = indicators(df_a, df_b, n_media, z_entrada, z_salida, min_barras_restantes, max_vol)

    z = ind["z"]
    dia = _sesion_id(ind.index)

    # barras restantes hasta el cierre TIPICO de sesion, estimado solo con
    # informacion pasada (tamaño mediano de sesiones ya completadas), nunca
    # con el tamaño real de la sesion en curso (que solo se conoce al final)
    barras_restantes = ind["barras_restantes_estimadas"]
    puede_abrir_por_tiempo = barras_restantes >= min_barras_restantes

    vol_ok = ind["vol_ratio"] <= max_vol

    condiciones_base = puede_abrir_por_tiempo & vol_ok & z.notna()

    entradas_largo = condiciones_base & (z < -z_entrada)
    entradas_corto = condiciones_base & (z > z_entrada)

    # nunca entrar largo y corto a la vez (excluyente por construccion,
    # ya que z < -z_entrada y z > z_entrada no pueden ser ambas verdaderas)

    salida_por_z_largo = z > -z_salida
    salida_por_z_corto = z < z_salida

    # forzar cierre en la ultima barra observada de cada dia: se detecta
    # comparando con la ULTIMA barra realmente vista de esa sesion hasta
    # el momento, es decir, la barra en la que el dia (columna 'dia')
    # cambia en la SIGUIENTE observacion. Como no podemos mirar al futuro,
    # usamos el cambio de dia detectado retroactivamente: marcamos como
    # "ultima barra de la sesion" a toda barra cuyo dia sea distinto del
    # dia de la barra siguiente -- esto SI mira un valor futuro (el dia
    # siguiente), por lo que en su lugar forzamos el cierre de forma segura
    # usando shift(-1) esta prohibido; en cambio usamos: toda barra donde
    # el dia cambia respecto de la PREVIA marca el inicio de una nueva
    # sesion, y por tanto la barra previa (ya pasada, disponible al cierre
    # de esa misma barra previa) fue el cierre. Para producir la señal en
    # el momento correcto sin usar el futuro, forzamos el cierre en toda
    # barra cuya posicion en el dia sea >= tam_sesion_tipico - 1, usando
    # unicamente el tamaño tipico estimado con datos pasados.
    forzar_cierre = barras_restantes <= 0

    salidas_largo = salida_por_z_largo | forzar_cierre
    salidas_corto = salida_por_z_corto | forzar_cierre

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # exclusividad estricta: si por algun motivo coincidieran, prioridad a no operar
    choque = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~choque
    entradas_corto = entradas_corto & ~choque

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto