import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ancla": (10, 20, "int"),
    "umbral_dia": (0.1, 1.5, "float"),
    "ratio_act": (1.0, 3.0, "float"),
    "n_ref": (5, 40, "int"),
    "hold_bars": (1, 8, "int"),
}

# Dias de la semana (0=lunes ... 4=viernes) de mayor concentracion de
# liquidacion de derivados semanales sobre el oro (miercoles-viernes).
# Es un filtro fijo del universo operable, no un parametro optimizable.
_DIAS_ACTIVOS = {2, 3, 4}


def _prep(df, hora_ancla, n_ref):
    dia = df.index.normalize()

    # Apertura de la primera barra del dia: siempre ocurrida en o antes de
    # la barra actual dentro del mismo dia -> no usa informacion futura.
    day_open = df.groupby(dia)["open"].transform("first")
    ret_dia = df["close"] / day_open - 1.0

    # Volumen acumulado del dia hasta la barra actual (incluida): cumsum
    # respeta el orden temporal y solo suma barras pasadas del mismo dia.
    cum_vol_dia = df.groupby(dia)["volume"].cumsum()

    hora = df.index.hour
    es_ancla = pd.Series(hora == hora_ancla, index=df.index)

    # Valor de volumen acumulado en la barra ancla de cada dia (NaN si ese
    # dia no tiene barra a esa hora).
    anchor_vol = cum_vol_dia.where(es_ancla)
    serie_diaria = anchor_vol.groupby(dia).max()

    # Mediana de referencia usando SOLO los n_ref dias estrictamente
    # anteriores (shift(1) excluye el propio dia -> sin fuga de futuro).
    mediana_ref = serie_diaria.rolling(n_ref, min_periods=n_ref).median().shift(1)

    mediana_ref_barra = pd.Series(dia.map(mediana_ref), index=df.index)

    return ret_dia, cum_vol_dia, es_ancla, mediana_ref_barra


def indicators(df, hora_ancla, umbral_dia, ratio_act, n_ref, hold_bars):
    ret_dia, cum_vol_dia, es_ancla, mediana_ref_barra = _prep(df, hora_ancla, n_ref)
    vol_ratio = cum_vol_dia / mediana_ref_barra

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["cum_vol_dia"] = cum_vol_dia
    out["mediana_ref_vol"] = mediana_ref_barra
    out["vol_ratio"] = vol_ratio
    out["es_barra_ancla"] = es_ancla.astype(float)
    return out


def generate_signals(df, hora_ancla, umbral_dia, ratio_act, n_ref, hold_bars):
    ind = indicators(df, hora_ancla, umbral_dia, ratio_act, n_ref, hold_bars)

    umbral_frac = umbral_dia / 100.0
    dow = pd.Series(df.index.dayofweek, index=df.index)

    condicion_ancla = ind["es_barra_ancla"] > 0.5
    condicion_dia = ind["ret_dia"] > umbral_frac
    condicion_vol = ind["vol_ratio"] > ratio_act
    condicion_dow = dow.isin(_DIAS_ACTIVOS)

    entries = (condicion_ancla & condicion_dia & condicion_vol & condicion_dow).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    exits = pd.Series(False, index=df.index)

    retroceso = umbral_frac  # magnitud de retroceso que invalida el arrastre

    for i in np.flatnonzero(entries.to_numpy()):
        precio_entrada = close[i]
        nivel_invalidacion = precio_entrada * (1.0 - retroceso)
        limite = min(i + hold_bars, n - 1)

        salida_hecha = False
        j = i + 1
        while j <= limite:
            if close[j] < nivel_invalidacion:
                exits.iloc[j] = True
                salida_hecha = True
                break
            j += 1

        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits