import pandas as pd
import numpy as np

# Numero de barras de 1h en una sesion regular (aprox 6.5h en mercados US:
# 9:30-16:00 -> 7 barras horarias incluyendo la ultima parcial). Es un hecho
# estructural del calendario de mercado, no un dato derivado de precios
# futuros, por lo que se fija como constante y no como parametro libre.
NBARS_SESION = 7

PARAM_SPACE = {
    "umbral_cierre": (0.05, 0.95, "float"),
    "n_rango": (5, 60, "int"),
    "umbral_rango_mult": (0.5, 2.0, "float"),
}


def _session_id(df):
    # Identificador de sesion basado unicamente en la fecha del indice
    # (informacion de calendario conocida de antemano, no derivada de
    # precios futuros).
    return df.index.normalize()


def indicators(df, umbral_cierre, n_rango, umbral_rango_mult):
    session_date = _session_id(df)
    grp = df.groupby(session_date)

    # Numero de barra dentro de la sesion (0 = primera barra), calculado de
    # forma puramente causal con cumcount: en la barra t solo cuenta cuantas
    # barras de la MISMA sesion ya ocurrieron hasta t, sin mirar cuantas
    # barras tendra la sesion en total.
    bar_num = grp.cumcount()

    is_first_bar = (bar_num == 0)
    is_last_bar = (bar_num == (NBARS_SESION - 1))

    # Posicion del cierre dentro del rango de SU PROPIA barra (dato ya
    # materializado en cuanto la barra cierra, no usa informacion futura).
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_frac_in_bar = (df["close"] - df["low"]) / bar_range

    # Rango acumulado de la sesion actual hasta la barra actual (cummax/
    # cummin dentro del grupo de la sesion): en cualquier barra t solo usa
    # los high/low de barras de la MISMA sesion ya vistas (t' <= t), nunca
    # barras futuras. En la ultima barra de la sesion coincide exactamente
    # con el rango completo de la sesion, momento en el que ya es
    # informacion pasada/presente, no futura.
    session_high_so_far = grp["high"].cummax()
    session_low_so_far = grp["low"].cummin()
    session_range_so_far = session_high_so_far - session_low_so_far

    # Rango final de cada sesion (una fila por sesion), usado solo para
    # construir la mediana de sesiones PASADAS: se desplaza un periodo
    # (shift(1)) antes de usarse, de modo que el rango de la sesion actual
    # nunca se utiliza para evaluar su propia entrada; solo sesiones
    # estrictamente anteriores entran en la mediana.
    session_final_range = df["high"].groupby(session_date).max() - df["low"].groupby(session_date).min()
    session_final_range = session_final_range.sort_index()
    past_median_range = session_final_range.shift(1).rolling(
        n_rango, min_periods=n_rango
    ).median()

    # Se transmite el valor (ya desplazado, por ende causal) a cada barra
    # de su sesion correspondiente.
    past_median_broadcast = session_date.to_series(index=df.index).map(past_median_range)

    out = pd.DataFrame(index=df.index)
    out["bar_num_in_session"] = bar_num.astype(float)
    out["close_frac_in_bar"] = close_frac_in_bar
    out["session_range_so_far"] = session_range_so_far
    out["past_median_session_range"] = past_median_broadcast
    out["range_threshold"] = umbral_rango_mult * past_median_broadcast
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, umbral_cierre, n_rango, umbral_rango_mult):
    ind = indicators(df, umbral_cierre, n_rango, umbral_rango_mult)

    is_first_bar = ind["is_first_bar"] > 0.5
    is_last_bar = ind["is_last_bar"] > 0.5

    weak_close = ind["close_frac_in_bar"] <= umbral_cierre
    wide_session = ind["session_range_so_far"] > ind["range_threshold"]

    entries = is_last_bar & weak_close & wide_session
    entries = entries.fillna(False)

    # Salida incondicional en el cierre de la primera barra de la sesion
    # siguiente (hold fijo de una barra tras el hueco).
    exits = is_first_bar.fillna(False)

    return entries, exits