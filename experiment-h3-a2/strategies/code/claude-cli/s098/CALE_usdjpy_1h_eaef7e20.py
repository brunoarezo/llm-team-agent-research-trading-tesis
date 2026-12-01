import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_lookback_days": (3, 10, "int"),
    "atr_period": (10, 40, "int"),
    "atr_stop_mult": (0.3, 2.0, "float"),
    "hold_bars": (3, 15, "int"),
    "min_entry_hour": (15, 23, "int"),
}


def indicators(df, ma_lookback_days, atr_period, atr_stop_mult, hold_bars, min_entry_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # --- ATR (Wilder simple version), 100% causal ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # --- Retorno de la sesion americana del dia en curso, hasta la barra actual ---
    # Aproximamos el inicio de la sesion americana con una hora fija (13:00 UTC, apertura NY).
    # El valor de apertura de sesion se fija en esa barra y se propaga solo hacia adelante
    # dentro del mismo dia (ffill intradia), por lo que nunca usa informacion futura.
    us_open_hour = 13
    mask_open = df.index.hour == us_open_hour
    session_open = open_.where(mask_open)
    session_open = session_open.groupby(df.index.date).ffill()
    us_session_return = (close - session_open) / session_open

    # --- Media de cierres de los N dias de trading previos (excluye el dia en curso) ---
    daily_close = close.resample("1D").last().dropna()
    ma_prev_daily = (
        daily_close.rolling(window=ma_lookback_days, min_periods=ma_lookback_days)
        .mean()
        .shift(1)
    )
    ma_prev_close = ma_prev_daily.reindex(df.index, method="ffill")

    out = pd.DataFrame(
        {
            "atr": atr,
            "us_session_return": us_session_return,
            "ma_prev_close": ma_prev_close,
            "close_vs_ma": close - ma_prev_close,
            "weekday": df.index.weekday.astype(float),
            "hour": df.index.hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_lookback_days, atr_period, atr_stop_mult, hold_bars, min_entry_hour):
    ind = indicators(df, ma_lookback_days, atr_period, atr_stop_mult, hold_bars, min_entry_hour)

    close = df["close"]
    weekday = df.index.weekday
    hour = df.index.hour

    is_friday = weekday == 4
    late_enough = hour >= min_entry_hour
    weak_close = (ind["us_session_return"] < 0).fillna(False)
    below_ma = (close < ind["ma_prev_close"]).fillna(False)

    base_mask = pd.Series(is_friday & late_enough, index=df.index) & weak_close & below_ma

    # Nos quedamos solo con la primera barra de cada viernes que cumple la condicion,
    # para no abrir varias entradas el mismo dia. El cumsum solo mira barras pasadas
    # y presentes dentro del mismo dia, nunca futuras.
    date_arr = df.index.date
    day_cumsum = base_mask.groupby(date_arr).cumsum()
    entries = (base_mask & (day_cumsum == 1)).fillna(False).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)

    # Salida por tiempo: hold_bars barras despues de la entrada (mirar "hacia adelante"
    # desde una entrada ya conocida no es leakage: solo cuenta barras transcurridas).
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Barras transcurridas desde la ultima entrada (causal: ffill de un indice pasado).
    entry_pos = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    bars_since_entry = idx_arr - entry_pos.values  # NaN -> comparaciones dan False

    in_position = (bars_since_entry >= 0) & (bars_since_entry < hold_bars)

    atr_val = ind["atr"]
    entry_price = pd.Series(
        np.where(entries.values, close.values, np.nan), index=df.index
    ).ffill()
    atr_at_entry = pd.Series(
        np.where(entries.values, atr_val.values, np.nan), index=df.index
    ).ffill()
    stop_level = entry_price - atr_stop_mult * atr_at_entry

    stop_hit = pd.Series(in_position, index=df.index) & (close < stop_level)
    stop_hit = stop_hit.fillna(False)

    exits = (time_exit | stop_hit).fillna(False).astype(bool)

    return entries, exits