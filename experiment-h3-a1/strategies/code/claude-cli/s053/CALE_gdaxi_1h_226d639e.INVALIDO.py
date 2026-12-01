import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "q": (0.1, 1.5, "float"),          # umbral de retorno nocturno, en múltiplos de sigma_n
    "stop_mult": (0.5, 3.0, "float"),  # multiplicador de sigma_n para el stop intradía
    "sigma_window": (20, 120, "int"),  # nº de sesiones para estimar sigma_n
    "vol_window": (10, 60, "int"),     # nº de sesiones para la mediana de volumen
}


def _daily_bar_series(df, col, hour):
    """Serie diaria (índice = día normalizado) con el valor de `col` en la
    barra horaria que empieza a las `hour` UTC de cada sesión."""
    mask = df.index.hour == hour
    s = df.loc[mask, col].copy()
    s.index = df.index[mask].normalize()
    # si por algún motivo hay duplicados en un mismo día, nos quedamos con el último
    s = s[~s.index.duplicated(keep="last")]
    return s.sort_index()


def _core(df, q, stop_mult, sigma_window, vol_window):
    sigma_window = int(sigma_window)
    vol_window = int(vol_window)

    close_0607 = _daily_bar_series(df, "close", 6)   # cierre barra 06:00-07:00
    close_0708 = _daily_bar_series(df, "close", 7)   # cierre barra 07:00-08:00 (precio de entrada)
    close_1516 = _daily_bar_series(df, "close", 15)  # cierre barra 15:00-16:00 (cierre europeo)
    vol_0708 = _daily_bar_series(df, "volume", 7)    # volumen de la barra europea de apertura

    # --- retorno nocturno: close(06-07) de hoy vs close(15-16) de la sesión anterior ---
    all_days = close_0607.index.union(close_1516.index)
    close_0607_full = close_0607.reindex(all_days)
    close_1516_full = close_1516.reindex(all_days)
    prev_close_1516 = close_1516_full.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rn_full = np.log(close_0607_full / prev_close_1516)
    rn = rn_full.reindex(close_0607.index)

    # sigma_n: volatilidad histórica del retorno nocturno, excluyendo el día actual
    min_p_sigma = max(5, sigma_window // 3)
    sigma_n = rn.shift(1).rolling(sigma_window, min_periods=min_p_sigma).std()

    # mediana de volumen de la barra europea de apertura, excluyendo el día actual
    min_p_vol = max(5, vol_window // 2)
    vol_median = vol_0708.shift(1).rolling(vol_window, min_periods=min_p_vol).median()

    # --- días en los que coinciden barra 06-07, 07-08 y estadísticos ya calculados ---
    common_days = close_0607.index.intersection(vol_0708.index)

    rn_c = rn.reindex(common_days)
    sigma_c = sigma_n.reindex(common_days)
    entry_price_c = close_0708.reindex(common_days)
    vol_c = vol_0708.reindex(common_days)
    vol_median_c = vol_median.reindex(common_days)

    cond_return = rn_c < (-q * sigma_c)
    cond_volume = vol_c > vol_median_c
    entry_signal_daily = (cond_return & cond_volume).fillna(False)

    stop_level_daily = entry_price_c * (1.0 - stop_mult * sigma_c)
    stop_level_daily = stop_level_daily.where(entry_signal_daily)

    return {
        "rn": rn_c,
        "sigma_n": sigma_c,
        "vol_median": vol_median_c,
        "entry_price": entry_price_c,
        "stop_level": stop_level_daily,
        "entry_signal_daily": entry_signal_daily,
        "common_days": common_days,
    }


def indicators(df, q, stop_mult, sigma_window, vol_window):
    core = _core(df, q, stop_mult, sigma_window, vol_window)

    out = pd.DataFrame(index=df.index)
    out["overnight_return"] = np.nan
    out["sigma_n"] = np.nan
    out["volume_median"] = np.nan
    out["entry_price"] = np.nan
    out["stop_level"] = np.nan

    mask_0708 = df.index.hour == 7
    row_day = df.index.normalize()

    rn_map = core["rn"].reindex(row_day[mask_0708]).values
    sigma_map = core["sigma_n"].reindex(row_day[mask_0708]).values
    volmed_map = core["vol_median"].reindex(row_day[mask_0708]).values
    price_map = core["entry_price"].reindex(row_day[mask_0708]).values
    stop_map = core["stop_level"].reindex(row_day[mask_0708]).values

    out.loc[mask_0708, "overnight_return"] = rn_map
    out.loc[mask_0708, "sigma_n"] = sigma_map
    out.loc[mask_0708, "volume_median"] = volmed_map
    out.loc[mask_0708, "entry_price"] = price_map
    out.loc[mask_0708, "stop_level"] = stop_map

    return out


def generate_signals(df, q, stop_mult, sigma_window, vol_window):
    core = _core(df, q, stop_mult, sigma_window, vol_window)

    row_day = df.index.normalize()
    hours = df.index.hour

    entry_day_flag = core["entry_signal_daily"].reindex(row_day).fillna(False).values
    stop_level_per_row = core["stop_level"].reindex(row_day).values

    entries = pd.Series(False, index=df.index)
    mask_0708 = hours == 7
    entries[mask_0708] = entry_day_flag[mask_0708]

    # salida obligatoria al cierre de la barra 15:00-16:00 del mismo día
    mandatory_exit = (hours == 15) & entry_day_flag

    # salida anticipada: el low de una barra intradía perfora el stop
    with np.errstate(invalid="ignore"):
        stop_breach = (
            (df["low"].values <= stop_level_per_row)
            & entry_day_flag
            & (hours >= 8)
            & (hours <= 15)
        )
    stop_breach = np.nan_to_num(stop_breach.astype(float), nan=0.0).astype(bool) & entry_day_flag

    exits = pd.Series(mandatory_exit | stop_breach, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits