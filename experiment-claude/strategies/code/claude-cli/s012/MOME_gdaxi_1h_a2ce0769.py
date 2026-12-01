import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_sesiones": (10, 40, "int"),
    "umbral_entrada": (0.0, 1.0, "float"),
    "ma_periodo": (20, 80, "int"),
    "margen_salida": (0.0, 1.0, "float"),
}


def _session_components(df, lookback_sesiones):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    day = pd.Series(idx.normalize(), index=idx)

    is_open_bar = hour == 9
    is_decision_bar = hour == 11
    is_morning = hour.isin([9, 10, 11])

    open_masked = df["open"].where(is_open_bar)
    close_masked = df["close"].where(is_decision_bar)
    high_masked = df["high"].where(is_morning)
    low_masked = df["low"].where(is_morning)

    # Valores conocidos en el instante en que ocurren, propagados solo hacia
    # adelante dentro del mismo dia (nunca hacia atras): sin fuga temporal.
    session_open = open_masked.groupby(day).ffill()
    close_11 = close_masked.groupby(day).ffill()

    high_running = high_masked.groupby(day).cummax().groupby(day).ffill()
    low_running = low_masked.groupby(day).cummin().groupby(day).ffill()
    morning_range = high_running - low_running

    # Serie diaria (una fila por sesion) para normalizar SOLO con sesiones
    # previas ya cerradas: shift(1) antes de la mediana movil.
    daily_morning_range = morning_range.groupby(day).last()
    daily_norm_factor = (
        daily_morning_range.shift(1)
        .rolling(lookback_sesiones, min_periods=lookback_sesiones)
        .median()
    )
    norm_factor = daily_norm_factor.reindex(day.values)
    norm_factor.index = df.index
    norm_factor = norm_factor.replace(0.0, np.nan)

    return hour, day, session_open, close_11, morning_range, norm_factor


def indicators(df, lookback_sesiones, umbral_entrada, ma_periodo, margen_salida):
    hour, day, session_open, close_11, morning_range, norm_factor = _session_components(
        df, lookback_sesiones
    )

    r_raw = close_11 - session_open
    r_norm = r_raw / norm_factor

    ma_close = df["close"].rolling(ma_periodo, min_periods=ma_periodo).mean()

    threshold_price = session_open - margen_salida * morning_range

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["session_open"] = session_open
    out["close_11"] = close_11
    out["morning_range"] = morning_range
    out["norm_factor"] = norm_factor
    out["r_raw"] = r_raw
    out["r_norm"] = r_norm
    out["ma_close"] = ma_close
    out["threshold_price"] = threshold_price
    return out


def generate_signals(df, lookback_sesiones, umbral_entrada, ma_periodo, margen_salida):
    ind = indicators(df, lookback_sesiones, umbral_entrada, ma_periodo, margen_salida)

    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    is_decision_bar = hour == 11
    is_close_bar = hour == 17
    is_afternoon_bar = hour.isin([12, 13, 14, 15, 16])

    valid_entry = ind["r_norm"].notna() & ind["ma_close"].notna()
    entry_condition = (ind["r_norm"] > umbral_entrada) & (df["close"] > ind["ma_close"]) & valid_entry

    entries = pd.Series(False, index=df.index)
    entries.loc[is_decision_bar] = entry_condition.loc[is_decision_bar]

    # Bandera de "hoy ya se entro", propagada solo hacia adelante dentro del dia.
    entered_today = entries.groupby(day).cummax()

    early_exit_condition = (
        is_afternoon_bar
        & entered_today
        & ind["threshold_price"].notna()
        & (df["close"] < ind["threshold_price"])
    )

    exits = pd.Series(False, index=df.index)
    exits.loc[is_close_bar] = True
    exits = exits | early_exit_condition

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits