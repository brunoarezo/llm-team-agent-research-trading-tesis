import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesion": (5, 60, "int"),
    "umbral_desac": (0.002, 0.03, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "max_barras": (4, 30, "int"),
    "frac_salida": (0.1, 0.9, "float"),
}

# Constantes estructurales del calendario de mercado (no son parámetros libres):
# bloque horario de 2h que contiene el cierre de subasta de Xetra (~17:30 CET/CEST)
# y hora aproximada de apertura de la sesión de contado europea.
_HORA_APERTURA_EUROPA = 8
_HORA_CIERRE_EUROPA = 16


def _construir_indicadores(df_a, df_b, n_sesion, umbral_desac, mult_rango,
                            max_barras, frac_salida):
    idx = df_a.index

    is_close = pd.Series(idx.hour == _HORA_CIERRE_EUROPA, index=idx)
    en_sesion_europa = pd.Series(
        (idx.hour >= _HORA_APERTURA_EUROPA) & (idx.hour <= _HORA_CIERRE_EUROPA),
        index=idx,
    )
    dia = pd.Series(idx.date, index=idx)

    close_a = df_a["close"]
    close_b = df_b["close"]
    high_a = df_a["high"]
    low_a = df_a["low"]

    # Rango acumulado (causal) de la sesión europea de gdaxi: desde la apertura
    # hasta la barra actual, solo dentro de la ventana horaria europea.
    high_sesion = high_a.where(en_sesion_europa)
    low_sesion = low_a.where(en_sesion_europa)
    cummax_high = high_sesion.groupby(dia).cummax()
    cummin_low = low_sesion.groupby(dia).cummin()
    rango_intradia = cummax_high - cummin_low
    rango_sesion_serie = rango_intradia.where(is_close)

    # Retornos de cada instrumento medidos SOLO en las barras de cierre europeo,
    # sobre las últimas n_sesion sesiones ya cerradas (subserie propia, sin
    # mirar barras futuras).
    close_a_sesion = close_a.where(is_close).dropna()
    close_b_sesion = close_b.where(is_close).dropna()
    ret_a_sesion = close_a_sesion.pct_change(n_sesion)
    ret_b_sesion = close_b_sesion.pct_change(n_sesion)

    ret_gdaxi_sesion = ret_a_sesion.reindex(idx)
    ret_sp500_sesion = ret_b_sesion.reindex(idx)
    desacople = ret_gdaxi_sesion - ret_sp500_sesion

    # Rango medio "normal" de las n_sesion sesiones PREVIAS (excluye la sesión
    # actual, ya que esta se usa como referencia a comparar, no como parte de
    # su propio promedio).
    rango_sesion_valores = rango_sesion_serie.dropna()
    rango_medio_prev_valores = rango_sesion_valores.shift(1).rolling(n_sesion).mean()
    rango_medio_prev = rango_medio_prev_valores.reindex(idx)

    out = pd.DataFrame(index=idx)
    out["is_close_europa"] = is_close.astype(bool)
    out["ret_gdaxi_sesion"] = ret_gdaxi_sesion
    out["ret_sp500_sesion"] = ret_sp500_sesion
    out["desacople"] = desacople
    out["rango_sesion"] = rango_sesion_serie
    out["rango_medio_prev"] = rango_medio_prev
    out["limite_rango"] = mult_rango * rango_medio_prev
    out["umbral_desac"] = umbral_desac
    out["umbral_recomposicion"] = frac_salida * umbral_desac
    out["max_barras"] = max_barras
    return out


def indicators(df_a, df_b, n_sesion, umbral_desac, mult_rango, max_barras, frac_salida):
    return _construir_indicadores(
        df_a, df_b, n_sesion, umbral_desac, mult_rango, max_barras, frac_salida
    )


def generate_signals(df_a, df_b, n_sesion, umbral_desac, mult_rango, max_barras, frac_salida):
    ind = _construir_indicadores(
        df_a, df_b, n_sesion, umbral_desac, mult_rango, max_barras, frac_salida
    )
    idx = df_a.index
    n = len(idx)

    is_close = ind["is_close_europa"].to_numpy()
    desacople = ind["desacople"].to_numpy()
    rango_sesion = ind["rango_sesion"].to_numpy()
    rango_medio_prev = ind["rango_medio_prev"].to_numpy()

    cond_valida = (
        is_close
        & ~np.isnan(desacople)
        & ~np.isnan(rango_medio_prev)
        & ~np.isnan(rango_sesion)
    )
    filtro_ruido = cond_valida & (rango_sesion <= mult_rango * rango_medio_prev)

    entra_largo_bruto = filtro_ruido & (desacople < -umbral_desac)
    entra_corto_bruto = filtro_ruido & (desacople > umbral_desac)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    umbral_recomposicion = frac_salida * umbral_desac

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        estado_inicial = posicion

        if estado_inicial == 1:
            barras_transcurridas = i - barra_entrada
            salir = barras_transcurridas >= max_barras
            if not salir and is_close[i] and not np.isnan(desacople[i]):
                if desacople[i] >= -umbral_recomposicion:
                    salir = True
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barra_entrada = -1

        elif estado_inicial == -1:
            barras_transcurridas = i - barra_entrada
            salir = barras_transcurridas >= max_barras
            if not salir and is_close[i] and not np.isnan(desacople[i]):
                if desacople[i] <= umbral_recomposicion:
                    salir = True
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barra_entrada = -1

        if estado_inicial == 0:
            if entra_largo_bruto[i]:
                entradas_largo[i] = True
                posicion = 1
                barra_entrada = i
            elif entra_corto_bruto[i]:
                entradas_corto[i] = True
                posicion = -1
                barra_entrada = i

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto