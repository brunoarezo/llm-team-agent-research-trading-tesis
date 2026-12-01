import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_min": (5.0, 40.0, "float"),
    "vol_max": (60.0, 95.0, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (3, 10, "int"),
}


def _session_open_mask(df, ma_n):
    # Identifica la primera barra de cada día (proxy de apertura de sesión de contado en NY,
    # asumiendo hora del servidor alineada con dicha apertura: cambio de fecha del índice).
    dates = df.index.normalize()
    is_first_of_day = dates != pd.Series(dates, index=df.index).shift(1)
    is_first_of_day.iloc[0] = True
    return is_first_of_day


def indicators(df, atr_n, vol_min, vol_max, ma_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentiles móviles del ATR sobre las últimas 250 barras (solo pasado, sin centrar)
    atr_pct_low = atr.rolling(250, min_periods=atr_n).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )
    atr_pct_high = atr_pct_low  # mismo estadístico; se compara contra dos umbrales distintos

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    is_first_of_day = _session_open_mask(df, ma_n).astype(float)

    # Cierre de la última barra de la sesión previa: el último close antes de que
    # empiece el nuevo día (shift(1) sobre close, tomado en la barra de apertura).
    prev_session_close = close.shift(1)

    gap_shift = close - prev_session_close

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_percentile": atr_pct_low,
            "ma": ma,
            "is_session_open": is_first_of_day,
            "prev_session_close": prev_session_close,
            "gap_shift": gap_shift,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_min, vol_max, ma_n, hold_bars):
    close = df["close"]
    ind = indicators(df, atr_n, vol_min, vol_max, ma_n, hold_bars)

    is_open = ind["is_session_open"].astype(bool)
    gap_up = ind["gap_shift"] > 0
    vol_ok = (ind["atr_percentile"] >= vol_min) & (ind["atr_percentile"] <= vol_max)
    trend_ok = close > ind["ma"]

    entries = is_open & gap_up & vol_ok & trend_ok
    entries = entries.fillna(False)

    atr_at_entry = ind["atr"].where(entries).ffill()
    entry_price = close.where(entries).ffill()

    ret_from_entry = (close - entry_price) / entry_price
    stop_atr = 1.5
    stop_level = -stop_atr * (atr_at_entry / entry_price)
    stop_hit = ret_from_entry < stop_level

    n = len(df)
    idx_pos = np.arange(n)
    entry_idx = pd.Series(np.where(entries.to_numpy(), idx_pos, np.nan), index=df.index).ffill()
    bars_since_entry = idx_pos - entry_idx.to_numpy()
    time_exit = bars_since_entry >= hold_bars

    in_position_area = entry_idx.notna()
    exits = in_position_area & (stop_hit.to_numpy() | time_exit)
    exits = pd.Series(exits, index=df.index).fillna(False)

    return entries, exits