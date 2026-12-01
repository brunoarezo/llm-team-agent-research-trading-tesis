import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "n_rango": (5, 40, "int"),
    "pct_rango_max": (0.5, 1.0, "float"),
    "salida_barras": (1, 6, "int"),
    "usar_filtro_rango": (0, 1, "int"),
}


def indicators(df, hora_entrada, n_rango, pct_rango_max, salida_barras, usar_filtro_rango):
    idx = df.index
    dow = idx.dayofweek  # 0=lunes ... 4=viernes, 5=sabado, 6=domingo
    hour = idx.hour

    es_viernes = pd.Series(dow == 4, index=idx)

    # Barra viernes cuyo cierre cae en la ventana de cierre de sesion americana:
    # aproximamos "ultima barra del viernes en la ventana" como la barra viernes
    # con hora >= hora_entrada y hora < hora_entrada + 4 (ancho de una barra 4h).
    en_ventana_cierre = (hour >= hora_entrada) & (hour < hora_entrada + 4)
    candidata_viernes = es_viernes & pd.Series(en_ventana_cierre, index=idx)

    # Rango de la barra actual, usado para medir expansion reciente sin mirar el futuro.
    rango = (df["high"] - df["low"]).astype(float)

    # Percentil del rango de la barra actual frente a las n_rango barras previas
    # (ventana pasada, sin incluir el futuro): usamos rolling con la barra actual
    # como ultimo punto de la ventana -> solo pasado y presente.
    def _pct_rank_last(x):
        # posicion relativa del ultimo valor dentro de la ventana (0..1)
        last = x[-1]
        return (x <= last).mean()

    rango_pctl = rango.rolling(window=n_rango, min_periods=n_rango).apply(
        _pct_rank_last, raw=True
    )

    # Marca de reapertura semanal: primera barra cuyo dia de semana es
    # distinto y posterior (domingo o lunes) al del viernes anterior,
    # detectada como cambio de "semana ISO" respecto a la barra previa.
    semana_iso = idx.isocalendar().week.astype(int)
    anio_iso = idx.isocalendar().year.astype(int)
    clave_semana = anio_iso * 100 + semana_iso
    clave_semana = pd.Series(clave_semana.values, index=idx)
    nueva_semana = clave_semana != clave_semana.shift(1)
    nueva_semana.iloc[0] = False

    out = pd.DataFrame(index=idx)
    out["rango"] = rango
    out["rango_pctl"] = rango_pctl
    out["candidata_viernes"] = candidata_viernes.astype(float)
    out["nueva_semana"] = nueva_semana.astype(float)
    out["hour"] = hour
    out["dow"] = dow
    return out


def generate_signals(df, hora_entrada, n_rango, pct_rango_max, salida_barras, usar_filtro_rango):
    ind = indicators(df, hora_entrada, n_rango, pct_rango_max, salida_barras, usar_filtro_rango)
    n = len(df)

    candidata = ind["candidata_viernes"].astype(bool)
    filtro_ok = (ind["rango_pctl"] <= pct_rango_max) | ind["rango_pctl"].isna()
    if usar_filtro_rango >= 1:
        entradas_base = candidata & filtro_ok
    else:
        entradas_base = candidata

    # Solo se toma la PRIMERA barra candidata de cada viernes (evita
    # entradas multiples dentro de la misma ventana de cierre semanal).
    dow = ind["dow"]
    es_viernes = dow == 4
    grupo_semana = (es_viernes != es_viernes.shift(1)).cumsum()
    grupo_semana = grupo_semana.where(es_viernes)
    primera_del_grupo = entradas_base & (
        entradas_base.groupby(grupo_semana).cumsum() == 1
    )
    entradas = primera_del_grupo.fillna(False).astype(bool)
    entradas.iloc[0] = False  # no hay barra previa para comparar semana

    entradas_np = entradas.to_numpy()
    nueva_semana_np = ind["nueva_semana"].to_numpy().astype(bool)

    salidas = np.zeros(n, dtype=bool)

    barras_en_pos = 0
    en_posicion = False
    contando_reapertura = False
    contador_reapertura = 0

    for i in range(n):
        if en_posicion:
            if contando_reapertura:
                if nueva_semana_np[i]:
                    contando_reapertura = False
                    contador_reapertura = 1
                    if contador_reapertura >= salida_barras:
                        salidas[i] = True
                        en_posicion = False
                        continue
            else:
                contador_reapertura += 1
                if contador_reapertura >= salida_barras:
                    salidas[i] = True
                    en_posicion = False
                    continue

        if (not en_posicion) and entradas_np[i]:
            en_posicion = True
            contando_reapertura = True
            contador_reapertura = 0

    entradas_out = pd.Series(entradas_np, index=df.index)
    salidas_out = pd.Series(salidas, index=df.index)
    return entradas_out, salidas_out