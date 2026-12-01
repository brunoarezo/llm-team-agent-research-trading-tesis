import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_fds": (0.003, 0.03, "float"),
    "hold_bars": (4, 40, "int"),
    "m_stop": (1.0, 5.0, "float"),
    "atr_period": (10, 48, "int"),
    "entry_hour": (0, 23, "int"),
}


def _weekend_return(df, entry_hour):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6
    hour = idx.hour

    log_close = np.log(df["close"])

    # Última barra del viernes (dow==4), última barra registrada ese día
    is_friday = dow == 4
    friday_close = log_close.where(is_friday)
    friday_close = friday_close.ffill()
    # marca la fecha del viernes usado, para evitar mezclar semanas distintas
    friday_date = pd.Series(idx.normalize(), index=idx).where(is_friday).ffill()

    # Última barra del domingo antes de entry_hour
    is_sunday_pre_h = (dow == 6) & (hour < entry_hour)
    sunday_close = log_close.where(is_sunday_pre_h)
    sunday_close = sunday_close.ffill()
    sunday_date = pd.Series(idx.normalize(), index=idx).where(is_sunday_pre_h).ffill()

    weekend_ret = sunday_close - friday_close

    # Válido solo si tenemos tanto viernes como domingo previo disponibles
    valid = friday_close.notna() & sunday_close.notna()
    weekend_ret = weekend_ret.where(valid)

    return weekend_ret, friday_date, sunday_date


def indicators(df, umbral_fds, hold_bars, m_stop, atr_period, entry_hour):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    weekend_ret, friday_date, sunday_date = _weekend_return(df, entry_hour)

    # ATR(atr_period) hasta la barra previa (shift(1) para no usar la barra actual)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    is_monday_entry_bar = (dow == 0) & (hour == entry_hour)

    out = pd.DataFrame(index=df.index)
    out["weekend_return"] = weekend_ret
    out["atr"] = atr
    out["is_monday_entry_bar"] = is_monday_entry_bar.astype(float)
    return out


def generate_signals(df, umbral_fds, hold_bars, m_stop, atr_period, entry_hour):
    ind = indicators(df, umbral_fds, hold_bars, m_stop, atr_period, entry_hour)

    entries = (
        (ind["is_monday_entry_bar"] > 0)
        & ind["weekend_return"].notna()
        & (ind["weekend_return"] < -umbral_fds)
    ).fillna(False)

    n = len(df)
    entry_pos = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    for pos in entry_pos:
        entry_price = close[pos]
        stop_level = entry_price - m_stop * atr_arr[pos] if not np.isnan(atr_arr[pos]) else -np.inf

        exit_pos = min(pos + hold_bars, n - 1)

        # Buscar salida anticipada por stop entre pos+1 y exit_pos
        stop_hit = None
        for j in range(pos + 1, exit_pos + 1):
            if close[j] < stop_level:
                stop_hit = j
                break

        final_exit_pos = stop_hit if stop_hit is not None else exit_pos
        exits.iloc[final_exit_pos] = True

    return entries, exits