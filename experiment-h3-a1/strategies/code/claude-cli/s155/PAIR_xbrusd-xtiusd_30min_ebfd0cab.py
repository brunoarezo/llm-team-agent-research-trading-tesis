import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del spread xbrusd-xtiusd por dislocacion de barra en 30min
#
# Brent (xbrusd) y WTI (xtiusd) comparten barril fisico: su diferencial esta
# anclado por arbitraje de transporte/almacenamiento que actua en semanas, no
# en horas. La ineficiencia explotable en 30min no es el nivel del spread,
# sino el desajuste de EJECUCION entre los dos libros cuando uno de los dos
# cruces recibe flujo de orden grande y el otro tarda en seguirlo: quien hace
# precio en un libro y no en el otro debe cubrirse en minutos, y ese flujo
# forzado es lo que paga la reversion.
#
# Se mide con d = r_a - r_b (retorno relativo de UNA sola barra, no del nivel
# acumulado) comparado contra su propia volatilidad reciente (s), desplazada
# una barra para no mirar la barra en curso. Una dislocacion de barra grande
# (|d| >> k*s) dispara la entrada contraria; se sale cuando el desajuste
# acumulado desde la entrada (cum_d) vuelve a cruzar cero, o al agotar
# hold_max barras.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "vol_n": (10, 100, "int"),      # ventana de la vol. movil del retorno relativo d
    "k": (1.0, 4.0, "float"),       # multiplicador de umbral sobre la vol. de d
    "hold_max": (5, 60, "int"),     # barras maximas en posicion
}


def indicators(df_a, df_b, vol_n, k, hold_max):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retornos de barra cerrada (usan solo close[t] y close[t-1])
    r_a = log_a.diff()
    r_b = log_b.diff()

    # retorno relativo de la barra: desajuste de ejecucion entre los dos libros
    d = r_a - r_b

    # volatilidad movil de d, desplazada una barra: en la barra t solo se
    # conoce la vol. estimada con datos hasta t-1, nunca la de la barra actual
    s_raw = d.rolling(window=vol_n, min_periods=vol_n).std()
    s = s_raw.shift(1)

    z = d / s.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_n, k, hold_max):
    ind = indicators(df_a, df_b, vol_n, k, hold_max)
    idx = ind.index
    d_vals = ind["d"].values
    s_vals = ind["s"].values
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0      # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1
    cum_d = 0.0

    for i in range(n):
        di = d_vals[i]
        si = s_vals[i]

        if position == 0:
            if np.isnan(di) or np.isnan(si) or si <= 0.0:
                continue

            if di <= -k * si:
                # Brent se quedo atras del WTI en esta barra: spread barato
                entradas_largo[i] = True
                position = 1
                entry_i = i
                cum_d = di
            elif di >= k * si:
                # Brent se adelanto al WTI en esta barra: spread caro
                entradas_corto[i] = True
                position = -1
                entry_i = i
                cum_d = di
        else:
            if not np.isnan(di):
                cum_d += di

            bars_held = i - entry_i
            reabsorbido_largo = position == 1 and cum_d >= 0.0
            reabsorbido_corto = position == -1 and cum_d <= 0.0
            agotado = bars_held >= hold_max

            if position == 1 and (reabsorbido_largo or agotado):
                salidas_largo[i] = True
                position = 0
                entry_i = -1
                cum_d = 0.0
            elif position == -1 and (reabsorbido_corto or agotado):
                salidas_corto[i] = True
                position = 0
                entry_i = -1
                cum_d = 0.0

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto