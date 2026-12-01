import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_bars": (2, 8, "int"),                 # nº de barras de 15min que forman el rango de apertura (2=30min .. 8=2h, centro ~5)
    "vol_mult": (0.8, 2.0, "float"),         # múltiplo de volumen exigido vs. la media histórica en la misma franja horaria
    "vol_lookback_days": (10, 40, "int"),    # nº de días previos usados para promediar el volumen de cada franja horaria
    "entry_cutoff_bars": (4, 24, "int"),     # nº de barras tras la apertura durante las que se permite entrar
}

# Constantes de sesión de Xetra/DAX (no son parámetros libres: son propiedades fijas del instrumento)
_OPEN_MINUTE = 9 * 60          # apertura del cash alemán: 09:00
_LAST_BAR_MINUTE = 17 * 60 + 15  # última barra de 15min completa antes del cierre (17:15-17:30)


def _time_keys(df):
    """Claves derivadas exclusivamente del propio timestamp de cada barra
    (no dependen de ninguna otra fila, así que no pueden filtrar información futura)."""
    idx = df.index
    minute_of_day = pd.Series(idx.hour * 60 + idx.minute, index=idx)
    date_key = pd.Series(idx.date, index=idx)
    return minute_of_day, date_key


def indicators(df, k_bars, vol_mult, vol_lookback_days, entry_cutoff_bars):
    minute_of_day, date_key = _time_keys(df)

    or_end_minute = _OPEN_MINUTE + k_bars * 15
    in_or_window = (minute_of_day >= _OPEN_MINUTE) & (minute_of_day < or_end_minute)

    # Máximo/mínimo del rango de apertura calculados como cummax/cummin DENTRO de cada
    # sesión: en cada barra usan solo esa barra y las anteriores del mismo día (nunca
    # barras futuras). Una vez terminada la ventana de apertura, se propagan hacia
    # adelante con ffill (que solo copia valores pasados, jamás futuros).
    or_high_raw = df["high"].where(in_or_window)
    or_low_raw = df["low"].where(in_or_window)

    or_high = or_high_raw.groupby(date_key).cummax()
    or_low = or_low_raw.groupby(date_key).cummin()
    or_high = or_high.groupby(date_key).ffill()
    or_low = or_low.groupby(date_key).ffill()
    or_mid = (or_high + or_low) / 2.0

    # Volumen medio de esa misma franja horaria (mismo minute_of_day) usando SOLO
    # los `vol_lookback_days` días anteriores: shift(1) excluye el propio día en
    # curso y rolling() mira hacia atrás en la secuencia de ese grupo.
    avg_volume = (
        df["volume"]
        .groupby(minute_of_day)
        .transform(lambda s: s.shift(1).rolling(vol_lookback_days, min_periods=5).mean())
    )
    volume_ratio = df["volume"] / avg_volume

    breakout_dist = df["close"] - or_high
    mid_dist = df["close"] - or_mid
    minutes_since_open = (minute_of_day - _OPEN_MINUTE).clip(lower=0)
    minutes_to_close = (_LAST_BAR_MINUTE - minute_of_day)

    out = pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "or_mid": or_mid,
            "avg_volume": avg_volume,
            "volume_ratio": volume_ratio,
            "breakout_dist": breakout_dist,
            "mid_dist": mid_dist,
            "minutes_since_open": minutes_since_open,
            "minutes_to_close": minutes_to_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_bars, vol_mult, vol_lookback_days, entry_cutoff_bars):
    ind = indicators(df, k_bars, vol_mult, vol_lookback_days, entry_cutoff_bars)
    minute_of_day, date_key = _time_keys(df)

    or_end_minute = _OPEN_MINUTE + k_bars * 15
    entry_cutoff_minute = _OPEN_MINUTE + entry_cutoff_bars * 15

    after_or = minute_of_day >= or_end_minute
    before_cutoff = minute_of_day <= entry_cutoff_minute
    valid = ind["or_high"].notna() & ind["avg_volume"].notna()

    breakout = df["close"] > ind["or_high"]
    vol_ok = ind["volume_ratio"] > vol_mult

    entry_raw = after_or & before_cutoff & breakout & vol_ok & valid

    # Una sola entrada por sesión: nos quedamos solo con la PRIMERA barra de cada
    # día en la que se cumple la condición (cumsum es causal, solo mira hacia atrás).
    entry_count = entry_raw.groupby(date_key).cumsum()
    entries = entry_raw & (entry_count == 1)

    stop_exit = df["close"] < ind["or_mid"]
    session_close_exit = minute_of_day >= _LAST_BAR_MINUTE
    exits = (stop_exit | session_close_exit) & ind["or_mid"].notna()

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits