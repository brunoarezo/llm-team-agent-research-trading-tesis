import numpy as np
import pandas as pd

# Franja horaria (UTC) declarada para la estrategia:
#  - Cierre americano: 21:00
#  - Apertura de Londres: 07:00
#  - Franja iliquida (Asia, sin arbitraje activo): [21:00, 06:59]
LONDON_OPEN_HOUR = 7
US_CLOSE_HOUR = 21

PARAM_SPACE = {
    "z_len": (10, 60, "int"),        # numero de sesiones pasadas para estandarizar el desvio nocturno
    "z_in": (1.0, 3.0, "float"),     # umbral de entrada en desviaciones tipicas
    "exit_mult": (0.5, 1.5, "float"),# fraccion/multiplo del desvio nocturno que se exige recuperar para salir antes
    "stop_mult": (1.0, 4.0, "float"),# multiplo del desvio nocturno que dispara la salida por continuacion adversa
}


def _session_frame(df_a, df_b):
    idx = df_a.index
    hour = idx.hour

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r_diff = (log_a.diff() - log_b.diff()).fillna(0.0)

    illiquid_mask = (hour >= US_CLOSE_HOUR) | (hour <= 6)
    hold_mask = (hour > LONDON_OPEN_HOUR) & (hour <= US_CLOSE_HOUR)
    entry_mask = pd.Series(hour == LONDON_OPEN_HOUR, index=idx)

    # dia de la franja iliquida: la tarde/noche americana se agrupa con la
    # manana asiatica que la sigue, hasta la apertura de Londres del dia D
    illiquid_day = pd.Series(idx.normalize(), index=idx)
    illiquid_day = illiquid_day.where(hour < US_CLOSE_HOUR, illiquid_day + pd.Timedelta(days=1))

    # dia de la sesion liquida: fecha natural (entrada 07:00 -> salida 21:00)
    trading_day = pd.Series(idx.normalize(), index=idx)

    masked_pre = r_diff.where(illiquid_mask, 0.0)
    d = masked_pre.groupby(illiquid_day).cumsum()

    d_entry = d.where(entry_mask).groupby(trading_day).ffill()

    masked_post = r_diff.where(hold_mask, 0.0)
    cum_since_entry = masked_post.groupby(trading_day).cumsum()

    return hour, entry_mask, hold_mask, trading_day, d, d_entry, cum_since_entry


def _zscore(d, entry_mask, z_len):
    d_entries = d[entry_mask]
    min_p = max(5, z_len // 4)
    sigma_entries = d_entries.rolling(window=z_len, min_periods=min_p).std()
    sigma = sigma_entries.reindex(d.index).ffill()
    z = d / sigma.replace(0.0, np.nan)
    return sigma, z


def indicators(df_a, df_b, z_len, z_in, exit_mult, stop_mult):
    hour, entry_mask, hold_mask, trading_day, d, d_entry, cum_since_entry = _session_frame(df_a, df_b)
    sigma, z = _zscore(d, entry_mask, z_len)

    out = pd.DataFrame(index=df_a.index)
    out["d"] = d
    out["d_entry"] = d_entry
    out["sigma"] = sigma
    out["z"] = z
    out["cum_since_entry"] = cum_since_entry
    out["target"] = exit_mult * d_entry.abs()
    out["stop_level"] = stop_mult * d_entry.abs()
    out["entry_bar"] = entry_mask
    out["hold_bar"] = hold_mask
    return out


def generate_signals(df_a, df_b, z_len, z_in, exit_mult, stop_mult):
    hour, entry_mask, hold_mask, trading_day, d, d_entry, cum_since_entry = _session_frame(df_a, df_b)
    sigma, z = _zscore(d, entry_mask, z_len)

    z_of_day = z.where(entry_mask).groupby(trading_day).ffill()

    long_day = z_of_day < -z_in
    short_day = z_of_day > z_in

    entry_dir = pd.Series(0.0, index=df_a.index)
    entry_dir[long_day] = 1.0
    entry_dir[short_day] = -1.0

    target = exit_mult * d_entry.abs()
    stop_level = stop_mult * d_entry.abs()
    progress = entry_dir * cum_since_entry

    recovered = progress >= target
    stopped = progress <= -stop_level
    time_exit = pd.Series(hour == US_CLOSE_HOUR, index=df_a.index)

    exit_signal = hold_mask & (recovered | stopped | time_exit)

    valid = z_of_day.notna() & d_entry.notna()

    entradas_largo = (entry_mask & long_day & valid).fillna(False)
    entradas_corto = (entry_mask & short_day & valid).fillna(False)
    salidas_largo = (exit_signal & long_day).fillna(False)
    salidas_corto = (exit_signal & short_day).fillna(False)

    return (
        entradas_largo.astype(bool),
        salidas_largo.astype(bool),
        entradas_corto.astype(bool),
        salidas_corto.astype(bool),
    )