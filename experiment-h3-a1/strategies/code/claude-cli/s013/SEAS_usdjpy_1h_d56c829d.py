import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_median_window": (10, 60, "int"),
    "mom_days": (2, 10, "int"),
    "sigma_window": (10, 60, "int"),
    "tp_mult": (0.3, 2.5, "float"),
    "sl_mult": (0.5, 3.5, "float"),
}


def _daily_tokyo_stats(df, vol_median_window, mom_days, sigma_window):
    idx = df.index
    dates = idx.normalize()
    hours = pd.Series(idx.hour, index=idx)

    tokyo_mask = (hours >= 0) & (hours <= 7)

    # volumen agregado de la sesion de Tokio (00:00-07:00 UTC), por fecha.
    # solo usa barras del propio dia hasta la hora 7 de ESE dia.
    vol_tokyo = pd.Series(np.where(tokyo_mask.values, df["volume"].values, np.nan), index=idx)
    daily_vol = vol_tokyo.groupby(dates).sum(min_count=1)

    # retorno de la sesion de Tokio: close de la barra 07:00 vs open de la barra 00:00
    open0 = df["open"].where(hours.values == 0).dropna()
    open0.index = open0.index.normalize()
    close7 = df["close"].where(hours.values == 7).dropna()
    close7.index = close7.index.normalize()
    daily_ret = (close7 - open0) / open0

    # estadisticos historicos: cada valor en la fecha D solo usa sesiones
    # cerradas hasta D inclusive (ventana rolling hacia atras, sin center)
    daily_vol_median = daily_vol.rolling(vol_median_window, min_periods=vol_median_window).median()
    daily_vol_ok = (daily_vol > daily_vol_median).astype(float)
    daily_cum_ret = daily_ret.rolling(mom_days, min_periods=mom_days).sum()
    daily_sigma = daily_ret.rolling(sigma_window, min_periods=sigma_window).std()

    # desplazamos UNA sesion: lo que se conoce al ABRIR el dia D es lo
    # calculado con datos hasta el ULTIMO dia habil YA CERRADO (D-1), nunca
    # datos de la propia sesion D (evita el look-ahead del intento anterior)
    vol_ok_prev = daily_vol_ok.shift(1)
    cum_ret_prev = daily_cum_ret.shift(1)
    sigma_prev = daily_sigma.shift(1)

    vol_ok_prev_bar = pd.Series(dates.map(vol_ok_prev.to_dict()).astype(float), index=idx)
    cum_ret_prev_bar = pd.Series(dates.map(cum_ret_prev.to_dict()).astype(float), index=idx)
    sigma_prev_bar = pd.Series(dates.map(sigma_prev.to_dict()).astype(float), index=idx)

    return vol_ok_prev_bar, cum_ret_prev_bar, sigma_prev_bar, hours


def indicators(df, vol_median_window, mom_days, sigma_window, tp_mult, sl_mult):
    vol_ok_prev_bar, cum_ret_prev_bar, sigma_prev_bar, hours = _daily_tokyo_stats(
        df, vol_median_window, mom_days, sigma_window
    )

    entry_open = df["open"].where(hours.values == 0).ffill()
    intraday_ret = (df["close"] - entry_open) / entry_open

    out = pd.DataFrame(index=df.index)
    out["prev_session_vol_ok"] = vol_ok_prev_bar
    out["prev_mom_cum_ret"] = cum_ret_prev_bar
    out["prev_session_sigma"] = sigma_prev_bar
    out["intraday_ret_since_open"] = intraday_ret
    out["tp_threshold"] = tp_mult * sigma_prev_bar
    out["sl_threshold"] = -sl_mult * sigma_prev_bar
    return out


def generate_signals(df, vol_median_window, mom_days, sigma_window, tp_mult, sl_mult):
    vol_ok_prev_bar, cum_ret_prev_bar, sigma_prev_bar, hours = _daily_tokyo_stats(
        df, vol_median_window, mom_days, sigma_window
    )

    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_hour0 = hours == 0
    is_monday = dow == 0
    is_friday = dow == 4

    vol_ok = vol_ok_prev_bar.fillna(0.0) >= 1.0
    mom_positive = cum_ret_prev_bar.fillna(-1.0) > 0.0

    monday_entry = is_hour0 & is_monday & vol_ok
    friday_entry = is_hour0 & is_friday & vol_ok & mom_positive

    entries = (monday_entry | friday_entry).fillna(False)

    # propaga la decision tomada en la barra 00:00 al resto de la sesion de
    # ese mismo dia mediante ffill causal (solo usa el propio valor pasado)
    entry_flag_hour0 = pd.Series(
        np.where(is_hour0.values, entries.astype(float).values, np.nan), index=df.index
    )
    in_session = entry_flag_hour0.ffill().fillna(0.0) >= 1.0

    entry_open = df["open"].where(hours.values == 0).ffill()
    intraday_ret = (df["close"] - entry_open) / entry_open

    tp_threshold = tp_mult * sigma_prev_bar
    sl_threshold = -sl_mult * sigma_prev_bar

    within_session_hours = (hours >= 1) & (hours <= 7)
    take_profit = in_session & within_session_hours & (intraday_ret > tp_threshold)
    stop_loss = in_session & within_session_hours & (intraday_ret < sl_threshold)
    scheduled_exit = in_session & (hours == 8)

    exits = (take_profit | stop_loss | scheduled_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)