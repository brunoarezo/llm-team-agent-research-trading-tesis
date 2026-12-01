import numpy as np
import pandas as pd

# Horas de referencia fijas (hora del índice, se asume alineado a una zona
# horaria única y consistente, p.ej. UTC o CET, a lo largo de toda la serie).
# HORA_REF: primera barra 1h completa tras la apertura europea (Frankfurt/Londres).
# HORA_CIERRE_REF: barra de referencia del cierre europeo previo a la noche.
HORA_REF = 8
HORA_CIERRE_REF = 16
# Ventana fija (no libre) para la sigma diaria usada en el filtro de tendencia.
VENTANA_SIGMA_DIARIA = 60

PARAM_SPACE = {
    "z_entry": (0.5, 3.0, "float"),
    "n_sigma": (50, 200, "int"),
    "trend_n": (5, 30, "int"),
    "trend_thr": (0.5, 3.0, "float"),
    "hold_max": (3, 16, "int"),
}


def indicators(df, z_entry, n_sigma, trend_n, trend_thr, hold_max):
    close = df["close"]
    log_close = np.log(close)

    hour = df.index.hour
    is_hora_ref = pd.Series(hour == HORA_REF, index=df.index)
    is_hora_cierre = pd.Series(hour == HORA_CIERRE_REF, index=df.index)

    # Retorno horario y su desviación estándar móvil (causal: rolling estándar
    # usa únicamente la barra actual y las n_sigma-1 anteriores, ya cerradas).
    hourly_ret = log_close.diff()
    sigma = hourly_ret.rolling(n_sigma).std()

    # Último cierre europeo conocido: se propaga hacia adelante desde la última
    # barra de hora_cierre_ref observada (ffill solo usa valores pasados).
    last_close_europe = log_close.where(is_hora_cierre).ffill()

    # Desplazamiento nocturno respecto al último cierre europeo conocido.
    ret_noche = log_close - last_close_europe
    z_score = ret_noche / sigma

    # Serie diaria de cierres en hora_cierre_ref (una observación por día hábil).
    cierre_series = log_close[is_hora_cierre]
    cierre_diff = cierre_series.diff()
    sigma_diaria_daily = cierre_diff.rolling(VENTANA_SIGMA_DIARIA).std()
    trend_ret_daily = cierre_series - cierre_series.shift(trend_n)

    # Se llevan las series diarias al índice horario mediante ffill (causal):
    # en cualquier barra, el valor disponible es el de la última barra de
    # hora_cierre_ref ya cerrada, nunca uno futuro.
    trend_ret = trend_ret_daily.reindex(df.index).ffill()
    sigma_diaria = sigma_diaria_daily.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["ret_noche"] = ret_noche
    out["sigma"] = sigma
    out["z_score"] = z_score
    out["last_close_europe"] = last_close_europe
    out["trend_ret"] = trend_ret
    out["sigma_diaria"] = sigma_diaria
    out["trend_umbral"] = -trend_thr * sigma_diaria
    out["is_hora_ref"] = is_hora_ref.astype(float)
    out["is_hora_cierre_ref"] = is_hora_cierre.astype(float)
    return out


def generate_signals(df, z_entry, n_sigma, trend_n, trend_thr, hold_max):
    ind = indicators(df, z_entry, n_sigma, trend_n, trend_thr, hold_max)

    close = df["close"]
    log_close = np.log(close)

    hour = df.index.hour
    is_hora_ref = hour == HORA_REF
    is_hora_cierre = hour == HORA_CIERRE_REF

    ret_noche = ind["ret_noche"]
    sigma = ind["sigma"]
    trend_ret = ind["trend_ret"]
    sigma_diaria = ind["sigma_diaria"]
    last_close_europe = ind["last_close_europe"]

    # Filtro de tendencia: si la tendencia de trend_n días es más negativa que
    # -trend_thr*sigma_diaria, el desplazamiento nocturno es información
    # (apreciación estructural del franco) y se bloquea la entrada.
    trend_block = trend_ret < (-trend_thr * sigma_diaria)

    valid = sigma.notna() & ret_noche.notna() & trend_ret.notna() & sigma_diaria.notna()

    raw_entry = (
        pd.Series(is_hora_ref, index=df.index)
        & (ret_noche <= -z_entry * sigma)
        & (~trend_block)
        & valid
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    log_close_arr = log_close.to_numpy()
    last_close_europe_arr = last_close_europe.to_numpy()
    is_hora_cierre_arr = np.asarray(is_hora_cierre)
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    entry_i = -1

    for i in range(n):
        if in_position:
            held = i - entry_i
            ref = last_close_europe_arr[i]
            cond_a = (not np.isnan(ref)) and (log_close_arr[i] >= ref)
            cond_b = held >= hold_max
            cond_c = bool(is_hora_cierre_arr[i])
            if cond_a or cond_b or cond_c:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_i = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits