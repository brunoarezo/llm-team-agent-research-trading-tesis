import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (10, 100, "int"),      # ventana para media/desviación del spread log
    "vol_len": (20, 200, "int"),    # ventana para la mediana de la desviación (filtro de amplitud)
    "z_in": (1.0, 3.0, "float"),    # umbral de z-score para entrar
    "z_out": (0.1, 1.5, "float"),   # umbral de z-score para salir
    "hold_max": (10, 200, "int"),   # barras máximas en posición
}


def _spread_z(df_a, df_b, z_len, vol_len):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"].astype(float)
    close_b = df_b.loc[common_idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=z_len, min_periods=z_len).mean()
    spread_std = spread.rolling(window=z_len, min_periods=z_len).std()
    zscore = (spread - spread_mean) / spread_std

    vol_median = spread_std.rolling(window=vol_len, min_periods=vol_len).median()
    vol_filter = spread_std > vol_median

    return spread, spread_mean, spread_std, zscore, vol_median, vol_filter


def indicators(df_a, df_b, z_len, vol_len, z_in, z_out, hold_max):
    spread, spread_mean, spread_std, zscore, vol_median, vol_filter = _spread_z(
        df_a, df_b, z_len, vol_len
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_median": vol_median,
            "vol_filter": vol_filter.astype(bool),
        }
    )
    return out


def generate_signals(df_a, df_b, z_len, vol_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_len, vol_len, z_in, z_out, hold_max)
    zscore = ind["zscore"]
    vol_filter = ind["vol_filter"]

    idx = zscore.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    z_vals = zscore.to_numpy()
    vf_vals = vol_filter.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vf = vf_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in and vf:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in and vf:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < z_out or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < z_out or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short