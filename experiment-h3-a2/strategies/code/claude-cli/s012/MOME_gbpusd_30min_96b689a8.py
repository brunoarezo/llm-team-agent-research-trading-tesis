import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_m": (0.0, 2.0, "float"),
    "ventana_sesiones": (8, 32, "int"),
    "factor_volumen": (0.5, 1.5, "float"),
}


def _session_masks(idx):
    h = idx.hour
    mi = idx.minute
    mask_0700 = (h == 7) & (mi == 0)
    mask_0930 = (h == 9) & (mi == 30)
    mask_window = np.isin(h, [7, 8, 9])
    mask_1000 = (h == 10) & (mi == 0)
    mask_1600 = (h == 16) & (mi == 0)
    mask_hold = (h >= 10) & (h < 16)
    return mask_0700, mask_0930, mask_window, mask_1000, mask_1600, mask_hold


def _session_series(df, ventana_sesiones):
    idx = df.index
    date_key = idx.normalize()
    mask_0700, mask_0930, mask_window, mask_1000, mask_1600, mask_hold = _session_masks(idx)

    open_0700_daily = df.loc[mask_0700, "open"].groupby(date_key[mask_0700]).first()
    close_0930_daily = df.loc[mask_0930, "close"].groupby(date_key[mask_0930]).first()
    vol_window_daily = df.loc[mask_window, "volume"].groupby(date_key[mask_window]).sum()

    all_dates = pd.DatetimeIndex(date_key.unique()).sort_values()
    open_0700_daily = open_0700_daily.reindex(all_dates)
    close_0930_daily = close_0930_daily.reindex(all_dates)
    vol_window_daily = vol_window_daily.reindex(all_dates)

    r_apertura_daily = (close_0930_daily - open_0700_daily) / open_0700_daily

    # Estadisticos calculados solo con sesiones previas ya cerradas: el rolling
    # se desplaza un paso (shift(1)) para excluir la sesion del propio dia.
    r_std_prev_daily = (
        r_apertura_daily.rolling(ventana_sesiones, min_periods=ventana_sesiones).std().shift(1)
    )
    vol_mediana_prev_daily = (
        vol_window_daily.rolling(ventana_sesiones, min_periods=ventana_sesiones).median().shift(1)
    )

    r_normalizada_daily = r_apertura_daily / r_std_prev_daily.replace(0.0, np.nan)

    # Estos valores de sesion solo se "revelan" en la barra de las 10:00, que es
    # cuando la ventana 07:00-10:00 esta completamente cerrada. En cualquier otra
    # barra del dia se dejan en NaN para no filtrar informacion futura hacia atras.
    r_apertura_bar = pd.Series(np.nan, index=idx)
    r_normalizada_bar = pd.Series(np.nan, index=idx)
    vol_ventana_bar = pd.Series(np.nan, index=idx)
    vol_mediana_bar = pd.Series(np.nan, index=idx)

    dates_at_1000 = date_key[mask_1000]
    r_apertura_bar.loc[mask_1000] = r_apertura_daily.reindex(dates_at_1000).values
    r_normalizada_bar.loc[mask_1000] = r_normalizada_daily.reindex(dates_at_1000).values
    vol_ventana_bar.loc[mask_1000] = vol_window_daily.reindex(dates_at_1000).values
    vol_mediana_bar.loc[mask_1000] = vol_mediana_prev_daily.reindex(dates_at_1000).values

    # El open de las 07:00 se conoce desde ese mismo instante, por lo que puede
    # propagarse hacia adelante dentro del mismo dia (nunca hacia atras ni entre dias).
    open_0700_bar_raw = pd.Series(np.nan, index=idx)
    open_0700_bar_raw.loc[mask_0700] = df.loc[mask_0700, "open"].values
    open_0700_ffill = open_0700_bar_raw.groupby(date_key).ffill()

    return {
        "r_apertura": r_apertura_bar,
        "r_normalizada": r_normalizada_bar,
        "vol_ventana_acumulado": vol_ventana_bar,
        "vol_mediana_previa": vol_mediana_bar,
        "open_0700": open_0700_ffill,
        "mask_1000": pd.Series(mask_1000, index=idx),
        "mask_1600": pd.Series(mask_1600, index=idx),
        "mask_hold": pd.Series(mask_hold, index=idx),
    }


def indicators(df, umbral_m, ventana_sesiones, factor_volumen):
    s = _session_series(df, ventana_sesiones)
    out = pd.DataFrame(index=df.index)
    out["r_apertura"] = s["r_apertura"]
    out["r_normalizada"] = s["r_normalizada"]
    out["vol_ventana_acumulado"] = s["vol_ventana_acumulado"]
    out["vol_mediana_previa"] = s["vol_mediana_previa"]
    out["vol_umbral"] = s["vol_mediana_previa"] * factor_volumen
    out["open_0700"] = s["open_0700"]
    return out


def generate_signals(df, umbral_m, ventana_sesiones, factor_volumen):
    s = _session_series(df, ventana_sesiones)

    cond_momentum = s["r_normalizada"] > umbral_m
    cond_flujo = s["vol_ventana_acumulado"] > (s["vol_mediana_previa"] * factor_volumen)

    entries = s["mask_1000"] & cond_momentum.fillna(False) & cond_flujo.fillna(False)
    entries = entries.fillna(False).astype(bool)

    stop_cond = s["mask_hold"] & (df["close"] < s["open_0700"])
    exits = (s["mask_1600"] | stop_cond).fillna(False).astype(bool)

    return entries, exits