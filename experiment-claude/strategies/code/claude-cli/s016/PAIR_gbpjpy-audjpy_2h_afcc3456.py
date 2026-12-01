import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Reversion del diferencial gbpjpy / audjpy tras choque de aversion al riesgo
#
# Ambos cruces comparten la pata yen: cuando entra flujo de cobertura/carry
# unwind el mercado los mueve por el MISMO motivo, pero el impacto por unidad
# de flujo difiere porque la profundidad de los dos libros es distinta. Eso
# abre un desajuste de ejecucion transitorio en el RETORNO de una barra (no
# en el nivel del spread, que no es estacionario). Se mide con el residuo de
# retorno res = r_gbpjpy - r_audjpy, normalizado por su propia volatilidad
# reciente, y solo se opera en las horas donde ese flujo de cobertura en yen
# realmente se ejecuta (solape Londres-NY o sesion de Tokio).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # M: barras para estimar la vol. del residuo
    "umbral_k": (1.0, 3.0, "float"),    # k: multiplo de sigma para disparar entrada
    "h_barras": (2, 20, "int"),         # H: limite temporal maximo de la posicion
    "frac_reversion": (0.2, 0.9, "float"),  # c: fraccion del residuo de señal que hay que revertir
    "stop_mult": (1.0, 4.0, "float"),   # w: multiplo del residuo de señal que activa el stop
}

_HORAS_VALIDAS = {0, 2, 8, 10, 12, 14}  # UTC: solape Londres-NY y sesion de Tokio


def _residuo_base(df_a, df_b, ventana):
    """Calcula el residuo de retorno de una barra y su volatilidad reciente.

    df_a = gbpjpy, df_b = audjpy. Usa exclusivamente informacion hasta la
    barra actual (retornos logaritmicos de cierre a cierre, desviacion tipica
    con ventana movil cerrada en la barra actual).
    """
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    r_g = np.log(close_a).diff()
    r_a = np.log(close_b).diff()
    res = r_g - r_a

    s = res.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    horas = pd.Series(idx.hour, index=idx)
    hora_valida = horas.isin(_HORAS_VALIDAS)

    return idx, r_g, r_a, res, s, hora_valida


def indicators(df_a, df_b, ventana, umbral_k, h_barras, frac_reversion, stop_mult):
    idx, r_g, r_a, res, s, hora_valida = _residuo_base(df_a, df_b, ventana)

    z = res / s.replace(0.0, np.nan)
    banda_larga = -umbral_k * s   # umbral inferior: res < banda_larga -> spread barato
    banda_corta = umbral_k * s    # umbral superior: res > banda_corta -> spread caro

    out = pd.DataFrame(
        {
            "r_gbpjpy": r_g,
            "r_audjpy": r_a,
            "res": res,
            "s": s,
            "z": z,
            "banda_larga": banda_larga,
            "banda_corta": banda_corta,
            "hora_valida": hora_valida.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_k, h_barras, frac_reversion, stop_mult):
    idx, r_g, r_a, res, s, hora_valida = _residuo_base(df_a, df_b, ventana)

    n = len(idx)
    res_vals = res.to_numpy()
    s_vals = s.to_numpy()
    hora_ok = hora_valida.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0        # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_res = 0.0      # residuo de la barra de señal (magnitud de referencia)
    cum_res = 0.0         # residuo acumulado desde la entrada (excluye barra de señal)
    bars_held = 0

    for i in range(n):
        r_i = res_vals[i]
        s_i = s_vals[i]
        valido = (not math.isnan(r_i)) and (not math.isnan(s_i)) and s_i > 0.0

        if posicion == 0:
            if valido and hora_ok[i]:
                if r_i < -umbral_k * s_i:
                    entradas_largo[i] = True
                    posicion = 1
                    entry_res = r_i
                    cum_res = 0.0
                    bars_held = 0
                elif r_i > umbral_k * s_i:
                    entradas_corto[i] = True
                    posicion = -1
                    entry_res = r_i
                    cum_res = 0.0
                    bars_held = 0
        else:
            bars_held += 1
            if not math.isnan(r_i):
                cum_res += r_i

            objetivo = frac_reversion * abs(entry_res)
            stop_dist = stop_mult * abs(entry_res)
            salir = False

            if posicion == 1:
                if cum_res >= objetivo:
                    salir = True
                elif cum_res <= -stop_dist:
                    salir = True
                elif bars_held >= h_barras:
                    salir = True
                if salir:
                    salidas_largo[i] = True
                    posicion = 0
            else:
                if cum_res <= -objetivo:
                    salir = True
                elif cum_res >= stop_dist:
                    salir = True
                elif bars_held >= h_barras:
                    salir = True
                if salir:
                    salidas_corto[i] = True
                    posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto