import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "imp_z": (0.3, 2.5, "float"),        # umbral de impulso normalizado en la barra de subasta
    "hold_bars": (2, 10, "int"),         # barras de 15min que se mantiene la posición
    "stop_atr": (0.4, 3.0, "float"),     # múltiplo de ATR(15min) para el stop de volatilidad
    "lookback": (10, 40, "int"),         # nº de sesiones pasadas para normalizar impulso/volumen
    "atr_period": (10, 30, "int"),       # periodo del ATR de 15min
}


def _berlin_minute_of_day(idx):
    """
    Convierte un DatetimeIndex (asumido en UTC, con o sin tz adjunta) a la hora
    local de Frankfurt/Xetra, aplicando manualmente la regla europea de DST
    (cambio el último domingo de marzo y el último domingo de octubre a las
    01:00 UTC), sin depender de bases de datos de zonas horarias externas.
    Devuelve el minuto del día (0-1439) en hora local de Berlín.
    """
    if idx.tz is not None:
        idx_naive = idx.tz_localize(None)
    else:
        idx_naive = idx

    years = idx_naive.year
    unique_years = np.unique(years)
    is_cest = np.zeros(len(idx_naive), dtype=bool)

    for yr in unique_years:
        march_range = pd.date_range(start=str(yr) + "-03-25", periods=7, freq="D")
        last_sunday_march = march_range[march_range.weekday == 6][-1]
        oct_range = pd.date_range(start=str(yr) + "-10-25", periods=7, freq="D")
        last_sunday_oct = oct_range[oct_range.weekday == 6][-1]
        dst_start = last_sunday_march + pd.Timedelta(hours=1)
        dst_end = last_sunday_oct + pd.Timedelta(hours=1)
        in_range = (idx_naive >= dst_start) & (idx_naive < dst_end)
        is_cest = is_cest | np.asarray(in_range)

    offset_hours = np.where(is_cest, 2, 1)  # CEST = UTC+2, CET = UTC+1
    minute_of_day = (idx_naive.hour * 60 + idx_naive.minute + offset_hours * 60) % 1440
    return minute_of_day


def indicators(df, imp_z, hold_bars, stop_atr, lookback, atr_period):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    minute_of_day = _berlin_minute_of_day(idx)
    # Barra que empieza a las 17:15 hora local de Frankfurt: cubre la subasta
    # de cierre oficial de las 17:30 CET/CEST del contado alemán.
    auction_start_minute = 17 * 60 + 15
    is_auction_bar = pd.Series(minute_of_day == auction_start_minute, index=idx)

    log_close = np.log(close)
    bar_ret = log_close.diff()  # retorno de la barra actual vs la anterior, causal

    dates = pd.Series(np.asarray(idx.date), index=idx)

    # Retorno e impulso solo en la barra de subasta (NaN en el resto)
    auction_ret = bar_ret.where(is_auction_bar)
    auction_ret_by_day = auction_ret.dropna()
    min_p = max(3, lookback // 4)
    auction_std_by_day = auction_ret_by_day.rolling(lookback, min_periods=min_p).std()
    auction_std_by_day = auction_std_by_day.replace(0.0, np.nan)
    auction_z_by_day = auction_ret_by_day / auction_std_by_day
    auction_return_z = auction_z_by_day.reindex(idx)

    # Volumen de la barra de subasta frente a su mediana histórica a esa hora
    auction_vol = volume.where(is_auction_bar)
    auction_vol_by_day = auction_vol.dropna()
    auction_vol_median_by_day = auction_vol_by_day.rolling(lookback, min_periods=min_p).median()
    auction_vol_median_by_day = auction_vol_median_by_day.replace(0.0, np.nan)
    auction_vol_ratio_by_day = auction_vol_by_day / auction_vol_median_by_day
    auction_volume_ratio = auction_vol_ratio_by_day.reindex(idx)

    # ATR(atr_period) de 15min, causal (True Range fila a fila)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_period, min_periods=atr_period).mean()

    stop_line = close - stop_atr * atr

    out = pd.DataFrame(index=idx)
    out["is_auction_bar"] = is_auction_bar.astype(float)
    out["auction_return"] = auction_ret
    out["auction_return_z"] = auction_return_z
    out["auction_volume_ratio"] = auction_volume_ratio
    out["atr"] = atr
    out["stop_line"] = stop_line
    out["imp_z_threshold"] = float(imp_z)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, imp_z, hold_bars, stop_atr, lookback, atr_period):
    ind = indicators(df, imp_z, hold_bars, stop_atr, lookback, atr_period)

    close = df["close"]
    idx = df.index
    n = len(df)
    dates = np.asarray(idx.date)

    # Condición de disparo: solo puede ser True en la propia barra de subasta,
    # porque fuera de ella auction_return_z / auction_volume_ratio son NaN.
    raw_cond = (ind["auction_return_z"] > imp_z) & (ind["auction_volume_ratio"] > 1.0)
    raw_cond = raw_cond.fillna(False)

    # Se entra en la barra SIGUIENTE a la de subasta (shift hacia adelante,
    # usa solo información ya conocida al cierre de la barra de subasta).
    entries = raw_cond.shift(1, fill_value=False)

    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    exits = pd.Series(False, index=idx)
    entry_positions = np.where(entries.to_numpy())[0]

    for pos in entry_positions:
        entry_price = close_vals[pos]
        atr_val = atr_vals[pos]
        if np.isnan(atr_val):
            stop_price = -np.inf
        else:
            stop_price = entry_price - stop_atr * atr_val

        entry_date = dates[pos]
        exit_pos = None
        last_allowed = min(pos + hold_bars, n - 1)

        for j in range(pos + 1, n):
            if dates[j] != entry_date:
                exit_pos = j
                break
            if close_vals[j] <= stop_price:
                exit_pos = j
                break
            if j >= last_allowed:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits