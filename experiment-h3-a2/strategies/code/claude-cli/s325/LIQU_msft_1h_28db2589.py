import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_rango": (0.55, 0.90, "float"),
    "n_rango": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, pct_rango, n_rango, hold_bars, bars_per_session):
    sess = _session_id(df.index)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # posición de la barra dentro de la sesión (0 = primera barra)
    bar_pos = sess.groupby(sess).cumcount()

    # máximo y mínimo acumulados dentro de la sesión, usando solo barras ya cerradas
    # (la barra actual todavía no se considera "cerrada" hasta que termine,
    # pero al evaluar en la penúltima barra usamos el acumulado hasta esa barra inclusive,
    # que ya está cerrada en ese momento)
    cum_high = high.groupby(sess).cummax()
    cum_low = low.groupby(sess).cummin()

    rango_sesion = (cum_high - cum_low) / close

    # último valor de rango_sesion de cada sesión completa (en la penúltima barra,
    # que es la posición bars_per_session - 2)
    is_penultima = bar_pos == (bars_per_session - 2)

    # serie que solo tiene valor en la penúltima barra, NaN en el resto
    rango_en_penultima = rango_sesion.where(is_penultima)

    # forward-fill dentro para tener el último rango de penúltima barra disponible,
    # pero solo usando información pasada (ffill normal, no bfill)
    rango_en_penultima_ffill = rango_en_penultima.ffill()

    # umbral: percentil de la distribución de las últimas n_rango sesiones
    # (usamos los valores históricos de rango_en_penultima, ya materializados)
    historial = rango_en_penultima.dropna()
    umbral_por_fecha = pd.Series(index=df.index, dtype=float)

    # calculamos el percentil rodante sobre los valores de rango en penúltima barra
    # alineado por fecha de sesión: para cada barra, tomamos las últimas n_rango
    # observaciones de rango_en_penultima ANTERIORES (estrictamente) a la sesión actual
    hist_vals = historial.values
    hist_idx = historial.index

    umbral_arr = np.full(len(df), np.nan)
    # para eficiencia, precomputamos el percentil rodante sobre la serie histórica
    # (shift(1) para no incluir el valor de la propia penúltima barra en su umbral)
    roll_pct = historial.shift(1).rolling(n_rango, min_periods=max(5, n_rango // 3)).quantile(pct_rango)
    roll_pct_ffill_full = roll_pct.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["rango_sesion_acumulado"] = rango_sesion
    out["rango_penultima_barra"] = rango_en_penultima_ffill
    out["umbral_rango"] = roll_pct_ffill_full
    out["es_penultima_barra"] = is_penultima
    return out


def generate_signals(df, pct_rango, n_rango, hold_bars, bars_per_session):
    ind = indicators(df, pct_rango, n_rango, hold_bars, bars_per_session)

    entries = (
        ind["es_penultima_barra"]
        & (ind["rango_penultima_barra"] > ind["umbral_rango"])
        & ind["umbral_rango"].notna()
    )

    sess = _session_id(df.index)
    bar_pos = ind["bar_pos"]

    # salida: hold_bars barras después de la reapertura, es decir en la barra
    # de posición (hold_bars - 1) de la sesión siguiente a la entrada.
    # Para construirlo sin mirar al futuro: recorremos el índice y, cuando
    # detectamos una entrada en la barra i (penúltima de la sesión s),
    # la salida se marca en la primera barra de la sesión s+1 cuya posición
    # sea igual a (hold_bars - 1). Esto se resuelve con desplazamientos
    # basados en el número de barras por sesión, que es información de
    # estructura del calendario (no del futuro).

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    # número de barras restantes desde la penúltima barra hasta el final de la
    # sesión (siempre 2: penúltima + última), más hold_bars barras de la
    # sesión siguiente.
    barras_hasta_fin_sesion = 2  # desde penúltima barra hasta cierre de sesión (incluida la última barra)
    desplazamiento = barras_hasta_fin_sesion - 1 + hold_bars  # índice relativo de la barra de salida

    n = len(df)
    for pos in entry_positions:
        salida_pos = pos + desplazamiento
        if salida_pos < n:
            exits.iloc[salida_pos] = True

    return entries, exits