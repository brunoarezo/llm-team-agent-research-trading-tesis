import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_win": (10, 40, "int"),      # sesiones usadas para el sigma horario y la mediana de volumen
    "k_sigma": (0.5, 3.0, "float"),  # umbral de desviaciones para la caida del bloque asiatico
    "tp_frac": (0.3, 2.0, "float"),  # fraccion de la desviacion asiatica exigida como take-profit
    "exit_hour": (10, 20, "int"),    # hora GMT de salida forzada (cierre de sesion, default 14)
}

ASIA_START_HOUR = 0
ASIA_END_HOUR = 6  # bloque asiatico: horas 00:00..06:00 GMT (7 barras)
N_BLOCK = ASIA_END_HOUR - ASIA_START_HOUR + 1


def _asian_block_features(df, vol_win):
    hour = df.index.hour
    day = df.index.normalize()
    in_block = (hour >= ASIA_START_HOUR) & (hour <= ASIA_END_HOUR)

    # open de la barra de las 00:00 GMT, propagado hacia adelante SOLO dentro del mismo dia
    open_00 = df["open"].where(hour == ASIA_START_HOUR)
    open_00_ff = open_00.groupby(day).ffill()

    # close de la barra de las 06:00 GMT, propagado hacia adelante SOLO dentro del mismo dia
    close_06 = df["close"].where(hour == ASIA_END_HOUR)
    close_06_ff = close_06.groupby(day).ffill()

    # retorno acumulado del bloque asiatico: NaN antes de las 06:00, valor fijo desde entonces
    asia_ret = close_06_ff / open_00_ff - 1.0

    # volumen acumulado del bloque, disponible (constante) desde el cierre de la barra 06:00
    vol_in_block = df["volume"].where(in_block, 0.0)
    asia_vol = vol_in_block.groupby(day).cumsum()
    asia_vol = asia_vol.where(hour >= ASIA_END_HOUR).groupby(day).ffill()

    # serie diaria (un valor por dia) del volumen del bloque -> mediana de las `vol_win` sesiones previas
    daily_vol = asia_vol[hour == ASIA_END_HOUR].copy()
    daily_vol.index = daily_vol.index.normalize()
    min_p_vol = max(5, vol_win // 2)
    daily_median = daily_vol.rolling(vol_win, min_periods=min_p_vol).median().shift(1)

    median_vol = pd.Series(daily_median.reindex(day).values, index=df.index)

    return asia_ret, asia_vol, median_vol, hour, day


def _sigma_scaled(df, vol_win):
    ret = df["close"].pct_change()
    window = vol_win * 24
    min_p = max(10, window // 2)
    sigma_hourly = ret.rolling(window, min_periods=min_p).std()
    return sigma_hourly * math.sqrt(N_BLOCK)


def _entries_and_prices(df, vol_win, k_sigma, hour, day, asia_ret, asia_vol, median_vol):
    sigma_scaled = _sigma_scaled(df, vol_win)
    threshold = -k_sigma * sigma_scaled

    raw_signal_06 = (asia_ret < threshold) & (asia_vol < median_vol) & (hour == ASIA_END_HOUR)
    signal_by_day = raw_signal_06[hour == ASIA_END_HOUR].copy()
    signal_by_day.index = signal_by_day.index.normalize()

    entry_flag_by_bar = signal_by_day.reindex(day).fillna(False).values
    entries = pd.Series((hour == ASIA_END_HOUR + 1) & entry_flag_by_bar, index=df.index)

    entry_price = df["open"].where(entries)
    entry_price_ff = entry_price.groupby(day).ffill()

    return entries, entry_price_ff, sigma_scaled, threshold


def indicators(df, vol_win, k_sigma, tp_frac, exit_hour):
    asia_ret, asia_vol, median_vol, hour, day = _asian_block_features(df, vol_win)
    entries, entry_price_ff, sigma_scaled, threshold = _entries_and_prices(
        df, vol_win, k_sigma, hour, day, asia_ret, asia_vol, median_vol
    )
    target_price = entry_price_ff * (1.0 + tp_frac * asia_ret.abs())

    out = pd.DataFrame(index=df.index)
    out["asia_ret"] = asia_ret
    out["asia_vol"] = asia_vol
    out["median_vol_20d"] = median_vol
    out["sigma_scaled"] = sigma_scaled
    out["threshold"] = threshold
    out["entry_price"] = entry_price_ff
    out["target_price"] = target_price
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, vol_win, k_sigma, tp_frac, exit_hour):
    asia_ret, asia_vol, median_vol, hour, day = _asian_block_features(df, vol_win)
    entries, entry_price_ff, sigma_scaled, threshold = _entries_and_prices(
        df, vol_win, k_sigma, hour, day, asia_ret, asia_vol, median_vol
    )

    target_price = entry_price_ff * (1.0 + tp_frac * asia_ret.abs())

    exit_hour_eff = int(np.clip(int(round(exit_hour)), ASIA_END_HOUR + 2, 23))
    has_position = entry_price_ff.notna()

    forced_exit = (hour == exit_hour_eff) & has_position
    tp_hit = (df["close"] >= target_price) & has_position & (hour > ASIA_END_HOUR + 1)

    exits = (forced_exit | tp_hit).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.astype(bool)
    return entries, exits