import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (0.5, 2.5, "float"),
    "stop_mult": (1.5, 4.0, "float"),
}

_SESSION_START_HOUR = 7
_ENTRY_HOUR = 12
_EXIT_HOUR = 20


def _causal_session_return(close, hour, date):
    log_close = np.log(close)
    start_log = log_close.where(hour == _SESSION_START_HOUR).groupby(date).ffill()
    entry_point = log_close.where(hour == _ENTRY_HOUR)
    r_at_entry = entry_point - start_log
    r = r_at_entry.groupby(date).ffill()
    return r, log_close


def _compute(df_a, df_b, ventana, umbral_z, stop_mult):
    idx = df_a.index
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)

    r_a, log_a = _causal_session_return(close_a, hour, date)
    r_b, log_b = _causal_session_return(close_b, hour, date)

    s = r_a - r_b

    daily_s = s.groupby(date).last()
    sigma_daily = daily_s.rolling(window=ventana, min_periods=ventana).std().shift(1)
    sigma_s = date.map(sigma_daily)

    zscore = s / sigma_s.replace(0.0, np.nan)

    entry_log_a = log_a.where(hour == _ENTRY_HOUR).groupby(date).ffill()
    entry_log_b = log_b.where(hour == _ENTRY_HOUR).groupby(date).ffill()
    spread_since_entry = (log_a - entry_log_a) - (log_b - entry_log_b)

    entradas_largo = (hour == _ENTRY_HOUR) & sigma_s.notna() & (s < -umbral_z * sigma_s)
    entradas_corto = (hour == _ENTRY_HOUR) & sigma_s.notna() & (s > umbral_z * sigma_s)

    raw_side = pd.Series(np.nan, index=idx)
    raw_side[entradas_largo] = 1.0
    raw_side[entradas_corto] = -1.0
    position_side = raw_side.groupby(date).ffill().fillna(0.0)

    stop_long = spread_since_entry < (-stop_mult * sigma_s)
    stop_short = spread_since_entry > (stop_mult * sigma_s)

    salidas_largo = (position_side == 1.0) & ((hour == _EXIT_HOUR) | stop_long.fillna(False))
    salidas_corto = (position_side == -1.0) & ((hour == _EXIT_HOUR) | stop_short.fillna(False))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "s": s,
            "sigma_s": sigma_s,
            "zscore": zscore,
            "spread_since_entry": spread_since_entry,
            "position_side": position_side,
        },
        index=idx,
    )

    return out, entradas_largo, salidas_largo, entradas_corto, salidas_corto


def indicators(df_a, df_b, ventana, umbral_z, stop_mult):
    out, _, _, _, _ = _compute(df_a, df_b, ventana, umbral_z, stop_mult)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, stop_mult):
    _, entradas_largo, salidas_largo, entradas_corto, salidas_corto = _compute(
        df_a, df_b, ventana, umbral_z, stop_mult
    )
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto