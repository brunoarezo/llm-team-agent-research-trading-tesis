import pandas as pd
import numpy as np

PARAM_SPACE = {
    "zwin": (50, 500, "int"),        # ventana para media/desv. del spread (z-score)
    "entry_z": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estandar
    "exit_z": (0.1, 1.2, "float"),   # umbral de reversion para salir
    "stop_z": (2.5, 5.0, "float"),   # umbral de stop por reajuste real del ratio
    "ratio_lead": (1.1, 3.5, "float"),  # cuanto debe haberse movido xagusd frente a xauusd
}

# Constantes fijas del diseño (no son parametros libres a optimizar)
_LEAD_BARS = 20        # barras para medir el movimiento reciente de cada pata
_VOL_WIN = 20           # ventana de volatilidad realizada del oro
_VOL_MED_WIN = 500      # ventana de la mediana de esa volatilidad (regimen)
_VOL_CAP = 1.8          # multiplicador maximo sobre la mediana de vol. permitido
_MAX_HOLD = 90          # barras maximas en zona de espera sin reversion
_SESSION_START_HOUR = 7   # inicio aprox. sesion Londres (hora del indice)
_SESSION_END_HOUR = 21    # fin aprox. solape Londres/Nueva York


def indicators(df_a, df_b, zwin, entry_z, exit_z, stop_z, ratio_lead):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(zwin, min_periods=zwin).mean()
    spread_std = spread.rolling(zwin, min_periods=zwin).std()
    z = (spread - spread_mean) / spread_std.replace(0, np.nan)

    # Atribucion: quien se ha movido en las ultimas _LEAD_BARS barras
    a_cum_ret = log_a - log_a.shift(_LEAD_BARS)
    b_cum_ret = log_b - log_b.shift(_LEAD_BARS)
    a_abs = a_cum_ret.abs()
    b_abs = b_cum_ret.abs()
    attribution_ratio = b_abs / a_abs.replace(0, np.nan)
    attribution_ok = (attribution_ratio >= ratio_lead).fillna(False)

    # Regimen de volatilidad del oro (pata dominante/macro)
    a_ret = log_a.diff()
    a_vol = a_ret.rolling(_VOL_WIN, min_periods=_VOL_WIN).std()
    a_vol_median = a_vol.rolling(_VOL_MED_WIN, min_periods=_VOL_WIN).median()
    vol_ratio = a_vol / a_vol_median.replace(0, np.nan)
    vol_regime_ok = (vol_ratio <= _VOL_CAP).fillna(False)

    # Filtro de sesion (Londres / Nueva York)
    hours = pd.Series(df_a.index.hour, index=df_a.index)
    in_session = (hours >= _SESSION_START_HOUR) & (hours <= _SESSION_END_HOUR)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["a_cum_ret_lead"] = a_cum_ret
    out["b_cum_ret_lead"] = b_cum_ret
    out["attribution_ratio"] = attribution_ratio
    out["attribution_ok"] = attribution_ok
    out["a_vol"] = a_vol
    out["a_vol_median"] = a_vol_median
    out["vol_ratio"] = vol_ratio
    out["vol_regime_ok"] = vol_regime_ok
    out["in_session"] = in_session
    return out


def generate_signals(df_a, df_b, zwin, entry_z, exit_z, stop_z, ratio_lead):
    ind = indicators(df_a, df_b, zwin, entry_z, exit_z, stop_z, ratio_lead)
    z = ind["z"]
    z_valid = z.notna()
    filters_ok = ind["attribution_ok"] & ind["vol_regime_ok"] & ind["in_session"]

    # Bandas de z mutuamente excluyentes por construccion (dependen del signo de z)
    entry_long_zone = (z < -entry_z) & (z >= -stop_z)
    entry_short_zone = (z > entry_z) & (z <= stop_z)

    stop_long = z < -stop_z
    stop_short = z > stop_z
    recovery_long = (z >= -exit_z) & (z < 0)
    recovery_short = (z <= exit_z) & (z > 0)
    hold_long_zone = (z >= -entry_z) & (z < -exit_z)
    hold_short_zone = (z <= entry_z) & (z > exit_z)

    entradas_largo = (entry_long_zone & filters_ok & z_valid).fillna(False)
    entradas_corto = (entry_short_zone & filters_ok & z_valid).fillna(False)

    # Salida por tiempo: solo dentro de la zona de espera (evita solaparse
    # con entradas del lado contrario, que exige z de signo opuesto)
    n = len(df_a)
    positions = pd.Series(np.arange(n), index=df_a.index)

    last_entry_long_pos = positions.where(entradas_largo).ffill()
    bars_since_long = positions - last_entry_long_pos
    timeout_long = hold_long_zone & (bars_since_long >= _MAX_HOLD)

    last_entry_short_pos = positions.where(entradas_corto).ffill()
    bars_since_short = positions - last_entry_short_pos
    timeout_short = hold_short_zone & (bars_since_short >= _MAX_HOLD)

    salidas_largo = ((stop_long | recovery_long | timeout_long) & z_valid).fillna(False)
    salidas_corto = ((stop_short | recovery_short | timeout_short) & z_valid).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto