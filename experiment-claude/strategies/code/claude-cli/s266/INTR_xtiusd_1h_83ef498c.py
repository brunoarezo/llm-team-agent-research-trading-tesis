import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_ref": (18, 22, "int"),
    "hora_entrada": (5, 9, "int"),
    "atr_n": (24, 72, "int"),
    "umbral_z": (0.5, 2.5, "float"),
    "tendencia_n": (120, 240, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_cierre_ref, hora_entrada, atr_n, umbral_z, tendencia_n):
    close = df["close"]
    hours = df.index.hour

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close.shift(1)

    is_ref_hour = (hours == hora_cierre_ref)
    is_entry_hour = (hours == hora_entrada)

    # Cierre de referencia (última barra de la sesión americana previa),
    # propagado hacia adelante hasta la siguiente hora de referencia.
    ref_close = close.where(is_ref_hour).ffill()
    # Cierre de referencia "previo" a la barra actual: si esta barra es la
    # propia hora de referencia, usamos el valor anterior a ella para no
    # mezclar la barra consigo misma.
    ref_close_prev = ref_close.shift(1).where(~is_ref_hour, ref_close.shift(1))
    ref_close_prev = ref_close.shift(1)
    ref_close_prev = ref_close_prev.combine_first(ref_close)

    log_ret_nocturno = np.log(close / ref_close_prev)
    atr_pct_at_entry = atr_pct

    z_noche = log_ret_nocturno / atr_pct_at_entry.replace(0, np.nan)

    tendencia_ref = close.shift(tendencia_n)
    sobre_tendencia = close > tendencia_ref

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_pct"] = atr_pct
    out["ref_close_prev"] = ref_close_prev
    out["log_ret_nocturno"] = log_ret_nocturno
    out["z_noche"] = z_noche
    out["tendencia_ref"] = tendencia_ref
    out["sobre_tendencia"] = sobre_tendencia.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_ref_hour"] = is_ref_hour.astype(float)
    return out


def generate_signals(df, hora_cierre_ref, hora_entrada, atr_n, umbral_z, tendencia_n):
    ind = indicators(df, hora_cierre_ref, hora_entrada, atr_n, umbral_z, tendencia_n)
    hours = df.index.hour

    is_entry_hour = hours == hora_entrada

    dislocacion = ind["z_noche"] < -umbral_z
    tendencia_ok = ind["sobre_tendencia"] > 0.5

    condicion_entrada_barra = is_entry_hour & dislocacion.fillna(False) & tendencia_ok.fillna(False)

    # La entrada se ejecuta en la apertura de la barra SIGUIENTE a la hora
    # de entrada (evita usar el cierre de la propia barra de señal como
    # precio de entrada instantáneo).
    entries = condicion_entrada_barra.shift(1).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_pct_arr = ind["atr_pct"].to_numpy()
    entries_arr = entries.to_numpy()
    hours_arr = hours.to_numpy()

    hold_max = max(tendencia_n // 8, 24)
    stop_atr = 2.0

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr_pct = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_atr_pct = atr_pct_arr[i] if not np.isnan(atr_pct_arr[i]) else 0.0
        else:
            bars_held = i - entry_idx
            hit_time_exit = hours_arr[i] == hora_cierre_ref
            hit_max_hold = bars_held >= hold_max
            stop_level = entry_low - stop_atr * entry_atr_pct * close[entry_idx]
            hit_stop = close[i] < stop_level

            if hit_time_exit or hit_max_hold or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr_pct = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits