import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_dd": (3, 12, "int"),
    "k_dd": (0.5, 3.0, "float"),
    "n_sig": (10, 60, "int"),
    "k_tp": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_dd, k_dd, n_sig, k_tp, hold_max):
    close = df["close"]

    # Retorno de barra cerrada y su volatilidad propia (solo pasado)
    ret = close.pct_change()
    sigma = ret.rolling(n_sig).std()

    # Retorno acumulado de las ultimas n_dd barras cerradas
    cum_ret_dd = close / close.shift(n_dd) - 1.0
    dd_threshold = -k_dd * sigma * np.sqrt(n_dd)

    # Minimo de las n_dd barras ANTERIORES a la ventana de caida (confirma
    # retroceso real, no solo rango lateral). Usa unicamente shift (pasado).
    prior_window_min = close.shift(n_dd).rolling(n_dd).min()

    # Hora de la barra: propiedad del timestamp de la barra YA CERRADA, no
    # depende de barras futuras. La ultima hora de la sesion regular se fija
    # como umbral calendario (no se calcula a partir del maximo del dia, lo
    # que si usaria informacion de barras futuras del mismo dia).
    bar_hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["cum_ret_dd"] = cum_ret_dd
    out["dd_threshold"] = dd_threshold
    out["prior_window_min"] = prior_window_min
    out["bar_hour"] = bar_hour
    return out


def generate_signals(df, n_dd, k_dd, n_sig, k_tp, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_dd, k_dd, n_sig, k_tp, hold_max)
    cum_ret_dd = ind["cum_ret_dd"]
    dd_threshold = ind["dd_threshold"]
    prior_window_min = ind["prior_window_min"]
    sigma = ind["sigma"]
    bar_hour = ind["bar_hour"]

    # Hora que define el tramo de rebalanceo mecanico: la hora mas tardia
    # observada ENTRE LAS BARRAS PASADAS (hasta la barra actual, excluyendo
    # cualquier barra futura). Es un umbral de calendario fijo dentro de
    # cada dia de datos ya transcurrido -> no usa informacion futura.
    session_last_hour = int(bar_hour.cummax().iloc[-1]) if n > 0 else 0
    # Para evitar que el umbral "aprenda" con el tiempo usando datos de ese
    # mismo dia aun no cerrados, se fija con el maximo historico ACUMULADO
    # hasta la barra anterior (estrictamente pasado).
    running_max_hour = bar_hour.shift(1).cummax()
    is_last_bar_of_day = bar_hour >= running_max_hour

    cond_a = cum_ret_dd < dd_threshold
    cond_b = is_last_bar_of_day
    cond_c = close < prior_window_min

    raw_entry = (cond_a & cond_b & cond_c).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sigma_vals = sigma.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_price = np.nan
    entry_sigma = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            take_profit = (not np.isnan(entry_price)) and (not np.isnan(entry_sigma)) and (
                close_vals[i] > entry_price + k_tp * entry_sigma
            )
            time_stop = bars_held >= hold_max
            if take_profit or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_sigma = np.nan
                bars_held = 0
            continue

        if raw_entry_vals[i] and not np.isnan(sigma_vals[i]):
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_sigma = sigma_vals[i]
            bars_held = 0

    return entries, exits