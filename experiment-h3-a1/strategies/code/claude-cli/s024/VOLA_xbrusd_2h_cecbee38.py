import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),        # ventana para el retorno normalizado y la volatilidad realizada
    "k_entrada": (1.0, 4.0, "float"),  # umbral de sobrerreaccion bajista en desviaciones tipicas
    "n_salida": (5, 30, "int"),     # ventana de la media movil de salida por retorno a la media
    "k_obj": (0.5, 3.0, "float"),   # objetivo de retorno normalizado acumulado desde la entrada
    "h_max": (5, 60, "int"),        # tope de barras en posicion
}


def indicators(df, n_vol, k_entrada, n_salida, k_obj, h_max):
    close = df["close"]

    ret = close.pct_change()
    vol = ret.rolling(n_vol).std()
    vol_safe = vol.replace(0.0, np.nan)

    z = ret / vol_safe

    ventana_regimen = 3 * n_vol
    vol_median = vol.rolling(ventana_regimen).median()
    vol_regime = (vol > vol_median).astype(float)

    ma_salida = close.rolling(n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_regime"] = vol_regime
    out["ma_salida"] = ma_salida
    return out


def generate_signals(df, n_vol, k_entrada, n_salida, k_obj, h_max):
    ind = indicators(df, n_vol, k_entrada, n_salida, k_obj, h_max)

    close_vals = df["close"].values
    z_vals = ind["z"].values
    vol_vals = ind["vol"].values
    vol_median_vals = ind["vol_median"].values
    ma_vals = ind["ma_salida"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_vol = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            z_i = z_vals[i]
            vol_i = vol_vals[i]
            vol_med_i = vol_median_vals[i]

            cond_entry = (
                not np.isnan(z_i)
                and not np.isnan(vol_i)
                and not np.isnan(vol_med_i)
                and z_i < -k_entrada
                and vol_i > vol_med_i
            )

            if cond_entry:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_vol = vol_i if vol_i > 0 else np.nan
                bars_in_pos = 0
        else:
            bars_in_pos += 1

            cum_ret_norm = np.nan
            if not np.isnan(entry_vol) and entry_vol > 0 and not np.isnan(entry_price):
                cum_ret_norm = (close_vals[i] / entry_price - 1.0) / entry_vol

            ma_i = ma_vals[i]
            cond_reversion = (not np.isnan(ma_i)) and close_vals[i] >= ma_i
            cond_target = (not np.isnan(cum_ret_norm)) and cum_ret_norm >= k_obj
            cond_time = bars_in_pos >= h_max

            if cond_reversion or cond_target or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_vol = np.nan
                bars_in_pos = 0

    return entries, exits