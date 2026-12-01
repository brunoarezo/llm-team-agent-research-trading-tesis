import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_apertura": (2, 4, "int"),
    "n_sesiones_vol": (10, 40, "int"),
    "vol_percentil": (40.0, 60.0, "float"),
    "salida_anticipada_activa": (0, 1, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_barras_apertura, n_sesiones_vol, vol_percentil, salida_anticipada_activa):
    idx = df.index
    fecha_sesion = _session_date(idx)

    # Posicion de cada barra dentro de su sesion (0 = primera barra del dia)
    pos_en_sesion = fecha_sesion.groupby(fecha_sesion).cumcount()
    pos_en_sesion.index = idx

    es_barra_apertura = pos_en_sesion < n_barras_apertura

    # Rango de apertura: max/min de las primeras n_barras_apertura barras de la sesion,
    # calculado de forma acumulada y luego "congelado" una vez pasado el rango.
    high_ap = df["high"].where(es_barra_apertura)
    low_ap = df["low"].where(es_barra_apertura)

    grp = fecha_sesion
    rango_max_acum = high_ap.groupby(grp).cummax()
    rango_min_acum = low_ap.groupby(grp).cummin()

    # Forward-fill dentro de cada sesion para que, tras terminar la ventana de apertura,
    # el valor quede fijo el resto del dia (sin usar informacion futura: solo se
    # propaga hacia adelante lo ya observado).
    rango_max = rango_max_acum.groupby(grp).ffill()
    rango_min = rango_min_acum.groupby(grp).ffill()

    rango_medio = (rango_max + rango_min) / 2.0

    # Franja horaria (hora:minuto) de cada barra, para comparar volumen contra la
    # misma franja en sesiones anteriores.
    franja = pd.Series(idx.strftime("%H:%M"), index=idx)

    # Volumen (tics = numero de operaciones aproximado por 'volume') de cada barra,
    # con su sesion y franja asociadas.
    vol_por_franja = pd.DataFrame({
        "fecha": fecha_sesion.values,
        "franja": franja.values,
        "volumen": df["volume"].values,
    }, index=idx)

    # Volumen "de sesion" por franja: una fila por (sesion, franja) -> volumen de esa barra.
    # Para cada barra, se calcula la mediana de esa misma franja en las N sesiones
    # ANTERIORES ya cerradas (shift(1) sobre el orden de sesiones, nunca la actual).
    def mediana_historica(g):
        g = g.sort_values("fecha")
        return g["volumen"].shift(1).rolling(window=n_sesiones_vol, min_periods=max(3, n_sesiones_vol // 3)).median()

    vol_por_franja = vol_por_franja.sort_index()
    mediana_vol_franja = (
        vol_por_franja.groupby("franja", group_keys=False)
        .apply(lambda g: mediana_historica(g))
    )
    mediana_vol_franja = mediana_vol_franja.reindex(idx)

    umbral_vol = mediana_vol_franja * (vol_percentil / 50.0)

    out = pd.DataFrame(index=idx)
    out["rango_apertura_max"] = rango_max
    out["rango_apertura_min"] = rango_min
    out["rango_apertura_medio"] = rango_medio
    out["mediana_vol_franja_historica"] = mediana_vol_franja
    out["umbral_vol"] = umbral_vol
    out["pos_en_sesion"] = pos_en_sesion
    out["es_barra_apertura"] = es_barra_apertura.astype(float)
    out["salida_anticipada_activa"] = float(salida_anticipada_activa)

    return out


def generate_signals(df, n_barras_apertura, n_sesiones_vol, vol_percentil, salida_anticipada_activa):
    ind = indicators(df, n_barras_apertura, n_sesiones_vol, vol_percentil, salida_anticipada_activa)
    idx = df.index
    fecha_sesion = _session_date(idx)

    pos_en_sesion = ind["pos_en_sesion"]
    rango_max = ind["rango_apertura_max"]
    rango_min = ind["rango_apertura_min"]
    rango_medio = ind["rango_apertura_medio"]
    umbral_vol = ind["umbral_vol"]

    # La barra "siguiente" a la ventana de apertura es aquella cuya posicion
    # en sesion es exactamente n_barras_apertura (primera barra tras el rango).
    es_primera_barra_tras_apertura = pos_en_sesion == n_barras_apertura

    ruptura_alcista = df["close"] > rango_max
    volumen_confirma = df["volume"] > umbral_vol

    entradas = (
        es_primera_barra_tras_apertura
        & ruptura_alcista
        & volumen_confirma
        & rango_max.notna()
        & umbral_vol.notna()
    ).fillna(False)

    # Salida de fin de sesion: ultima barra de 30min de cada sesion (la barra con
    # la posicion maxima dentro de esa sesion), determinado sin mirar al futuro
    # global: se apoya en el conteo total de barras por sesion ya observado al
    # cierre de cada dia (informacion disponible porque el calendario de sesiones
    # es conocido de antemano, no depende de valores de precio futuros).
    barras_por_sesion = pos_en_sesion.groupby(fecha_sesion).transform("max")
    es_ultima_barra_sesion = pos_en_sesion == barras_por_sesion

    salida_fin_sesion = es_ultima_barra_sesion

    # Salida anticipada: precio cae por debajo del punto medio del rango de apertura.
    salida_anticipada = (df["close"] < rango_medio) & rango_medio.notna()
    if salida_anticipada_activa < 0.5:
        salida_anticipada = pd.Series(False, index=idx)

    salidas = (salida_fin_sesion | salida_anticipada).fillna(False)

    return entradas, salidas