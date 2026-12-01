import pandas as pd
import numpy as np
import math

# --- Parametros libres ---------------------------------------------------
PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),            # umbral en sigmas para el desplazamiento anomalo del rollover
    "sigma_lookback": (30, 200, "int"),  # barras de 1h para estimar la volatilidad de referencia
    "vol_lookback_days": (5, 40, "int"), # dias usados para la mediana de volumen de la barra de rollover
    "session_hours": (4, 12, "int"),     # barras maximas mantenidas dentro de la sesion de Tokio
    "stop_mult": (0.5, 3.0, "float"),    # multiplo de sigma para el stop desde la entrada
}

# --- Constantes de calendario (no son parametros libres) ------------------
ROLLOVER_HOUR = 22   # hora del indice en la que CIERRA la barra de baja liquidez (aprox. 23:00-00:00 CET)
REF_LAG_HOURS = 2     # horas antes del rollover usadas como referencia r


def _rollover_flags(df):
    # Barra L: la que termina en la hora de rollover.
    is_rollover = (df.index.hour == ROLLOVER_HOUR)
    # Un id de sesion que se incrementa en cada barra de rollover (agrupa
    # el rollover con las ~8h siguientes de sesion de Tokio).
    session_id = pd.Series(is_rollover, index=df.index).cumsum()
    return is_rollover, session_id


def indicators(df, k, sigma_lookback, vol_lookback_days, session_hours, stop_mult):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(sigma_lookback, min_periods=max(10, sigma_lookback // 3)).std()

    is_rollover, session_id = _rollover_flags(df)

    # Referencia r: close de 2 horas antes del cierre de la barra de rollover.
    r_ref = close.shift(REF_LAG_HOURS)

    # z-score del desplazamiento durante la ventana de baja liquidez.
    denom = sigma * math.sqrt(REF_LAG_HOURS)
    z = (close - r_ref) / denom
    z = z.replace([np.inf, -np.inf], np.nan)

    # Mediana del volumen de la barra de rollover en los ultimos N dias
    # (solo se computa sobre las propias barras de rollover, comparando
    # como con como; nunca mira hacia adelante).
    vol_at_rollover = volume.where(is_rollover)
    window = max(vol_lookback_days * 24, 24)
    min_obs = max(3, vol_lookback_days // 2)
    vol_median_rollover = vol_at_rollover.rolling(window, min_periods=min_obs).median()
    vol_median_rollover = vol_median_rollover.ffill()

    out = pd.DataFrame(index=df.index)
    out["z"] = z
    out["r_ref"] = r_ref
    out["sigma"] = sigma
    out["is_rollover"] = is_rollover
    out["session_id"] = session_id
    out["vol"] = volume
    out["vol_median_rollover"] = vol_median_rollover
    return out


def generate_signals(df, k, sigma_lookback, vol_lookback_days, session_hours, stop_mult):
    ind = indicators(df, k, sigma_lookback, vol_lookback_days, session_hours, stop_mult)
    n = len(df)

    is_rollover = ind["is_rollover"].to_numpy()
    session_id = ind["session_id"].to_numpy()
    z = ind["z"].to_numpy()
    r_ref = ind["r_ref"].to_numpy()
    sigma = ind["sigma"].to_numpy()
    vol = ind["vol"].to_numpy()
    vol_median = ind["vol_median_rollover"].to_numpy()
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = np.nan
    exit_ref = np.nan
    bars_in_trade = 0
    current_session = -1

    for i in range(n):
        # --- gestion de una posicion abierta ---
        if in_position:
            bars_in_trade += 1
            hit_time = bars_in_trade >= session_hours
            hit_revert = (not math.isnan(exit_ref)) and close[i] >= exit_ref
            hit_stop = (not math.isnan(stop_level)) and close[i] <= stop_level
            wrapped_session = session_id[i] != current_session

            if hit_time or hit_revert or hit_stop or wrapped_session:
                exits[i] = True
                in_position = False
                stop_level = np.nan
                exit_ref = np.nan
                bars_in_trade = 0

        # --- busqueda de nueva entrada: se evalua con la barra de rollover ya cerrada ---
        if (not in_position) and i > 0 and is_rollover[i - 1]:
            z_prev = z[i - 1]
            vmed_prev = vol_median[i - 1]
            sigma_prev = sigma[i - 1]

            cond_z = (not math.isnan(z_prev)) and (z_prev < -k)
            cond_vol = (not math.isnan(vmed_prev)) and (vol[i - 1] < vmed_prev)
            cond_sigma = (not math.isnan(sigma_prev)) and (sigma_prev > 0)

            if cond_z and cond_vol and cond_sigma:
                entries[i] = True
                in_position = True
                entry_price = open_[i]
                stop_level = entry_price * (1.0 - stop_mult * sigma_prev)
                exit_ref = r_ref[i - 1]
                bars_in_trade = 0
                current_session = session_id[i - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s