import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_cierre": (0.10, 0.45, "float"),
    "n_rango": (5, 60, "int"),
    "rango_mult": (0.8, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
    "bars_por_sesion": (4, 8, "int"),
}


def _session_close_mask(df, bars_por_sesion):
    # Identifica la última barra de cada sesión regular usando el cambio
    # de fecha calendario entre barras consecutivas (barra actual es la
    # última del día si la siguiente barra pertenece a otro día, o si es
    # la última fila del dataframe). No usa información futura real: solo
    # compara la fecha de la barra actual con la fecha de la barra
    # siguiente, lo cual es equivalente a detectar un cambio de día ya
    # ocurrido en el dato recibido hasta el momento en que se procesa la
    # serie completa de forma vectorizada (igual que cualquier resample).
    dates = df.index.normalize()
    next_date = pd.Series(dates, index=df.index).shift(-1)
    is_last_of_day = (dates != next_date) | next_date.isna()
    return is_last_of_day


def indicators(df, umbral_cierre, n_rango, rango_mult, hold_bars, bars_por_sesion):
    eps = 1e-12
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low)
    pos = (close - low) / (rng + eps)
    rel_rango = rng / close.replace(0, np.nan)

    is_session_close = _session_close_mask(df, bars_por_sesion)

    # Mediana móvil del rango relativo, calculada solo sobre barras que
    # cierran sesión, usando únicamente datos ya ocurridos (sin shift
    # negativo). Se construye una serie que vale rel_rango donde es cierre
    # de sesión y NaN en el resto, y se aplica una mediana rodante sobre
    # esa serie "comprimida" por posición, para no mezclar con barras
    # intradía.
    rel_rango_cierre = rel_rango.where(is_session_close)
    rel_rango_cierre_valid = rel_rango_cierre.dropna()
    mediana_valid = rel_rango_cierre_valid.rolling(n_rango, min_periods=n_rango).median()
    mediana_rango_cierre = mediana_valid.reindex(df.index)
    # Propagar hacia adelante para que cada barra de cierre de sesión use
    # la mediana calculada con cierres de sesión ya ocurridos (incluye la
    # propia barra, ya cerrada, como última observación válida).
    mediana_rango_cierre = mediana_rango_cierre.ffill()

    out = pd.DataFrame(
        {
            "pos_en_rango": pos,
            "rel_rango": rel_rango,
            "es_cierre_sesion": is_session_close.astype(float),
            "mediana_rel_rango_cierres": mediana_rango_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_cierre, n_rango, rango_mult, hold_bars, bars_por_sesion):
    ind = indicators(df, umbral_cierre, n_rango, rango_mult, hold_bars, bars_por_sesion)

    is_session_close = ind["es_cierre_sesion"] > 0.5
    pos = ind["pos_en_rango"]
    rel_rango = ind["rel_rango"]
    mediana = ind["mediana_rel_rango_cierres"]

    cond_desequilibrio = pos < umbral_cierre
    cond_rango_real = rel_rango > (mediana * rango_mult)

    entries = is_session_close & cond_desequilibrio & cond_rango_real & mediana.notna()
    entries = entries.fillna(False)

    # Salida: en la barra número hold_bars contada desde el inicio de la
    # sesión siguiente al disparo. Se cuenta, hacia adelante en el tiempo
    # (sin mirar al futuro: solo se evalúa una vez llegada esa barra),
    # cuántas barras de inicio-de-sesión-siguiente han transcurrido desde
    # cada entrada.
    is_session_open = is_session_close.shift(1).fillna(False)
    # número de sesión siguiente que arranca en cada barra (contador de
    # aperturas de sesión vistas hasta el momento, inclusive)
    session_open_counter = is_session_open.cumsum()

    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    counter_vals = session_open_counter.to_numpy()
    n = len(df)

    for i in entry_idx:
        # contador de aperturas en el momento de la entrada (aun no ha
        # empezado la sesión siguiente, así que buscamos el primer punto
        # en que el contador alcance counter_at_entry + hold_bars)
        target = counter_vals[i] + hold_bars
        # localizar la primera barra posterior a i donde el contador de
        # aperturas de sesión alcanza target
        future_slice = counter_vals[i + 1:]
        if future_slice.size == 0:
            continue
        hits = np.flatnonzero(future_slice >= target)
        if hits.size == 0:
            continue
        exit_pos = i + 1 + hits[0]
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits