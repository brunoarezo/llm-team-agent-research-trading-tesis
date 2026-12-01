import pandas as pd
import numpy as np

# PARAM_SPACE
#   lookback:        ventana usada tanto para acumular los retornos como para
#                     estimar la volatilidad realizada de normalizacion.
#   zscore_lookback:  ventana sobre la que se calcula media/desviacion del
#                     spread para obtener su z-score.
#   entry_z:          umbral (en desviaciones) para abrir posicion en el spread.
#   exit_z:           umbral (en desviaciones) para cerrar por convergencia.
#   max_hold_bars:    numero maximo de barras en posicion antes de forzar salida.
PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "zscore_lookback": (10, 100, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold_bars": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, zscore_lookback, entry_z, exit_z, max_hold_bars):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    vol_a = ret_a.rolling(lookback).std().replace(0.0, np.nan)
    vol_b = ret_b.rolling(lookback).std().replace(0.0, np.nan)

    norm_ret_a = ret_a / vol_a
    norm_ret_b = ret_b / vol_b

    cum_a = norm_ret_a.rolling(lookback).sum()
    cum_b = norm_ret_b.rolling(lookback).sum()

    spread = cum_a - cum_b
    spread_mean = spread.rolling(zscore_lookback).mean()
    spread_std = spread.rolling(zscore_lookback).std().replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "vol_a": vol_a,
            "vol_b": vol_b,
            "norm_ret_a": norm_ret_a,
            "norm_ret_b": norm_ret_b,
            "cum_a": cum_a,
            "cum_b": cum_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, zscore_lookback, entry_z, exit_z, max_hold_bars):
    ind = indicators(df_a, df_b, lookback, zscore_lookback, entry_z, exit_z, max_hold_bars)
    z = ind["zscore"]

    idx = z.index
    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_position = 0

    for i in range(len(z_vals)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                position = 1
                bars_in_position = 0
                long_entries.iloc[i] = True
            elif zi > entry_z:
                position = -1
                bars_in_position = 0
                short_entries.iloc[i] = True

        elif position == 1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= max_hold_bars:
                long_exits.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= max_hold_bars:
                short_exits.iloc[i] = True
                position = 0
                bars_in_position = 0

    return long_entries, long_exits, short_entries, short_exits