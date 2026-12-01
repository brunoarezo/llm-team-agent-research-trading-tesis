import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_fin": (1, 5, "int"),               # nº de últimos días hábiles del mes que forman la ventana de entrada
    "hora_entrada": (6, 20, "int"),          # hora (0-23) de la barra candidata dentro de esos días
    "hold_bars": (1, 12, "int"),             # barras máximas mantenidas en posición
    "umbral_debilidad": (-0.02, 0.02, "float"),  # umbral de retorno intradía (close vs open del día) para considerar "debilidad"
}


def _bdays_to_month_end(idx):
    """Días hábiles de CALENDARIO (lun-vie) que faltan hasta el último día hábil
    del mes de cada fecha. 0 = es el último día hábil del mes.
    Se calcula solo a partir de la fecha (año/mes), nunca de los datos
    disponibles en el DataFrame, por lo que no depende de barras futuras."""
    dates = idx.normalize()
    d = dates.values.astype("datetime64[D]")
    month_end_calendar = (dates + pd.offsets.MonthEnd(0)).values.astype("datetime64[D]")
    last_bday = np.busday_offset(month_end_calendar, 0, roll="backward")
    pos = np.busday_count(d, last_bday)
    return pos.astype(float)


def _bdays_from_month_start(idx):
    """Días hábiles de CALENDARIO transcurridos desde el primer día hábil del
    mes de cada fecha. 0 = es el primer día hábil del mes.
    También es función pura de la fecha, no de los datos observados."""
    dates = idx.normalize()
    d = dates.values.astype("datetime64[D]")
    month_start_calendar = dates.to_period("M").to_timestamp(how="start").values.astype("datetime64[D]")
    first_bday = np.busday_offset(month_start_calendar, 0, roll="forward")
    pos = np.busday_count(first_bday, d)
    return pos.astype(float)


def _es_primera_barra_del_dia(idx):
    dates = idx.normalize()
    dias = pd.Series(dates, index=idx)
    return (dias.groupby(dias).cumcount() == 0).astype(float)


def _open_del_dia(df):
    dates = df.index.normalize()
    return df.groupby(dates)["open"].transform("first")


def indicators(df, dias_fin, hora_entrada, hold_bars, umbral_debilidad):
    idx = df.index

    bdays_fin_mes = pd.Series(_bdays_to_month_end(idx), index=idx)
    bdays_inicio_mes = pd.Series(_bdays_from_month_start(idx), index=idx)
    primera_barra_dia = pd.Series(_es_primera_barra_del_dia(idx), index=idx)

    open_dia = _open_del_dia(df)
    ret_intradia = (df["close"] - open_dia) / open_dia

    out = pd.DataFrame(index=idx)
    out["bdays_a_fin_de_mes"] = bdays_fin_mes
    out["bdays_desde_inicio_mes"] = bdays_inicio_mes
    out["es_primera_barra_dia"] = primera_barra_dia
    out["ret_intradia"] = ret_intradia
    return out


def generate_signals(df, dias_fin, hora_entrada, hold_bars, umbral_debilidad):
    idx = df.index
    n = len(df)

    ind = indicators(df, dias_fin, hora_entrada, hold_bars, umbral_debilidad)

    en_ventana_fin_mes = ind["bdays_a_fin_de_mes"] < dias_fin
    hora_ok = idx.hour == hora_entrada
    debilidad = ind["ret_intradia"] <= umbral_debilidad

    entries = pd.Series(en_ventana_fin_mes.values & hora_ok & debilidad.values, index=idx)
    entries = entries.fillna(False)

    # Marca de calendario para la salida forzada: primera barra del segundo
    # día hábil del mes (se evalúa en el mes siguiente porque las entradas
    # solo ocurren cerca del fin de mes, así que el próximo "segundo día
    # hábil" que aparece tras una entrada pertenece siempre al mes siguiente).
    marca_seg_dia = (ind["bdays_desde_inicio_mes"] == 1) & (ind["es_primera_barra_dia"] == 1.0)
    marca_pos = np.flatnonzero(marca_seg_dia.values)

    exits = np.zeros(n, dtype=bool)
    entry_pos = np.flatnonzero(entries.values)

    for i in entry_pos:
        objetivo_hold = i + int(hold_bars)
        j = np.searchsorted(marca_pos, i, side="right")
        if j < len(marca_pos):
            objetivo_calendario = marca_pos[j]
        else:
            objetivo_calendario = n - 1
        salida = min(objetivo_hold, objetivo_calendario, n - 1)
        exits[salida] = True

    exits = pd.Series(exits, index=idx)

    return entries, exits