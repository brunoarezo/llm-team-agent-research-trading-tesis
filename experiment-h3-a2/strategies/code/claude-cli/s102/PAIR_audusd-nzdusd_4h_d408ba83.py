import pandas as pd
import numpy as np

# Ventana fija (no es parámetro libre) usada solo para ubicar la dispersión
# reciente del residuo dentro de su propio historial y detectar el decil
# superior. No afecta la forma del cálculo, solo la profundidad de memoria.
VOL_RANK_WINDOW = 250

PARAM_SPACE = {
    "lookback": (20, 200, "int"),     # barras en 4h para el retorno acumulado y la desviación del residuo
    "z_entry": (1.0, 3.0, "float"),   # umbral de entrada en desviaciones estándar del residuo
    "z_exit": (0.0, 1.5, "float"),    # umbral de salida por reversión hacia cero
    "hold_max": (10, 120, "int"),     # barras máximas en posición antes de forzar cierre
    "vol_pct": (0.70, 0.95, "float"), # percentil máximo tolerado de la dispersión reciente (filtro de dislocación)
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno acumulado relativo a "lookback" barras atrás (causal: shift positivo)
    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    residual = ret_a - ret_b

    # Dispersión del propio residuo sobre la misma ventana lookback (causal)
    residual_std = residual.rolling(lookback, min_periods=lookback).std()
    residual_std_safe = residual_std.replace(0.0, np.nan)

    z = residual / residual_std_safe

    # Percentil causal de la dispersión reciente dentro de los últimos
    # VOL_RANK_WINDOW valores (incluye la barra actual, nunca barras futuras)
    def _causal_percentile(window):
        last = window[-1]
        if np.isnan(last):
            return np.nan
        valid = window[~np.isnan(window)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean()

    min_p = max(20, lookback // 2)
    vol_pctrank = residual_std.rolling(
        VOL_RANK_WINDOW, min_periods=min_p
    ).apply(_causal_percentile, raw=True)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "residual": residual,
            "residual_std": residual_std,
            "z": z,
            "vol_pctrank": vol_pctrank,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_pct)
    z = ind["z"]
    vol_rank = ind["vol_pctrank"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_rank.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]
        valid = not (np.isnan(zi) or np.isnan(vi))

        if position == 0:
            if valid and vi <= vol_pct:
                if zi < -z_entry:
                    entries_long.iat[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entries_short.iat[i] = True
                    position = -1
                    bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            close_by_time = bars_in_pos >= hold_max
            close_by_reversion = valid and zi >= -z_exit
            close_by_stop = valid and zi <= -3.0
            if close_by_reversion or close_by_stop or close_by_time:
                exits_long.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            close_by_time = bars_in_pos >= hold_max
            close_by_reversion = valid and zi <= z_exit
            close_by_stop = valid and zi >= 3.0
            if close_by_reversion or close_by_stop or close_by_time:
                exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short