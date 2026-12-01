import pandas as pd
import numpy as np

# Constantes estructurales de la estrategia (no son parámetros libres: son
# propiedades fijas del marco temporal y del indicador, conocidas de antemano,
# no derivadas de datos de precio futuros).
TIMEFRAME_HOURS = 4          # barras de 4h
ATR_PERIOD = 50              # ATR(50) según la idea
MAX_ACTIVE_WINDOW = 12       # tope de barras tras la entrada en que puede seguir activa la operación

PARAM_SPACE = {
    "hold_bars": (1, 8, "int"),
    "week_return_filter": (-0.03, 0.03, "float"),
    "atr_stop": (1.0, 5.0, "float"),
}


def _calendar_fields(df):
    """Campos de calendario propios de cada barra (no usan barras futuras)."""
    dow = pd.Series(df.index.dayofweek, index=df.index)   # 0=lunes ... 4=viernes
    hour = pd.Series(df.index.hour, index=df.index)
    # Última barra del día dado el timeframe fijo: cuando a la barra actual
    # le quedan menos de TIMEFRAME_HOURS horas para llegar a 24h. Es una
    # propiedad de la propia marca de tiempo de la barra, no de barras futuras.
    is_last_bar_of_day = hour >= (24 - TIMEFRAME_HOURS)
    is_last_friday_bar = (dow == 4) & is_last_bar_of_day
    is_last_monday_bar = (dow == 0) & is_last_bar_of_day
    return dow, hour, is_last_friday_bar, is_last_monday_bar


def _atr(df, period=ATR_PERIOD):
    prev_close = df["close"].shift(1)  # barra anterior: pasado, no futuro
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def _week_return(df, is_last_friday_bar):
    # Cierre del viernes de la semana en curso, usando solo la barra actual
    # (sin ninguna barra posterior).
    friday_close = df["close"].where(is_last_friday_bar)
    # Cierre del viernes ANTERIOR: desplazamos 1 barra hacia atrás (pasado)
    # y luego propagamos hacia adelante (ffill solo usa valores ya ocurridos).
    prev_friday_close = friday_close.shift(1).ffill()
    week_ret = df["close"] / prev_friday_close - 1.0
    return week_ret, prev_friday_close


def indicators(df, hold_bars, week_return_filter, atr_stop):
    dow, hour, is_last_friday_bar, is_last_monday_bar = _calendar_fields(df)
    atr = _atr(df)
    week_ret, prev_friday_close = _week_return(df, is_last_friday_bar)

    entry_price = df["close"].where(is_last_friday_bar)
    stop_level = entry_price - atr_stop * atr.where(is_last_friday_bar)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow.astype(float)
    out["is_last_friday_bar"] = is_last_friday_bar.astype(float)
    out["is_last_monday_bar"] = is_last_monday_bar.astype(float)
    out["atr"] = atr
    out["week_return"] = week_ret
    out["prev_friday_close"] = prev_friday_close
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    out["hold_bars_param"] = float(hold_bars)
    out["week_return_filter_param"] = float(week_return_filter)
    out["atr_stop_param"] = float(atr_stop)
    return out


def generate_signals(df, hold_bars, week_return_filter, atr_stop):
    dow, hour, is_last_friday_bar, is_last_monday_bar = _calendar_fields(df)
    atr = _atr(df)
    week_ret, prev_friday_close = _week_return(df, is_last_friday_bar)

    valid_filter = week_ret.notna()
    entries = is_last_friday_bar & valid_filter & (week_ret < week_return_filter)
    entries = entries.fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    entry_flags = entries.to_numpy()
    entry_pos = np.where(entry_flags, idx_arr, np.nan)
    last_entry_pos = pd.Series(entry_pos, index=df.index).ffill()
    bars_since_entry = idx_arr - last_entry_pos.to_numpy()
    has_entry_yet = last_entry_pos.notna().to_numpy()
    bars_since_entry = np.where(has_entry_yet, bars_since_entry, np.nan)
    bars_since_entry = pd.Series(bars_since_entry, index=df.index)

    active_window = bars_since_entry.notna() & (bars_since_entry >= 0) & (bars_since_entry <= MAX_ACTIVE_WINDOW)

    # Nivel de stop fijado en la barra de entrada (viernes), propagado solo
    # hacia adelante en el tiempo (ffill), nunca hacia atrás.
    entry_price_at_entry = df["close"].where(entries)
    atr_at_entry = atr.where(entries)
    stop_level_at_entry = entry_price_at_entry - atr_stop * atr_at_entry
    stop_level_series = stop_level_at_entry.ffill()

    hold_target = hold_bars + 1  # +1 porque la barra de entrada es bars_since_entry==0
    cond_hold = (bars_since_entry == hold_target)

    cond_monday_close = (
        is_last_monday_bar
        & (bars_since_entry >= 1)
        & (bars_since_entry <= 6)
    )

    cond_stop = (
        active_window
        & (bars_since_entry >= 1)
        & stop_level_series.notna()
        & (df["low"] <= stop_level_series)
    )

    exits = active_window & (cond_hold | cond_monday_close | cond_stop)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits