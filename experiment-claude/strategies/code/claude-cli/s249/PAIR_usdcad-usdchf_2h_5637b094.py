import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _compute_z(df_a, df_b, lookback, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    norm_a = log_a - log_a.shift(lookback)
    norm_b = log_b - log_b.shift(lookback)

    spread = norm_a - norm_b

    spread_mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    spread_std = spread.rolling(window=z_window, min_periods=z_window).std(ddof=0)

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    std_pct25 = spread_std.rolling(window=500, min_periods=z_window).quantile(0.25)

    return spread, spread_mean, spread_std, z, std_pct25


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    spread, spread_mean, spread_std, z, std_pct25 = _compute_z(
        df_a, df_b, lookback, z_window
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_pct25"] = std_pct25
    out["vol_ok"] = spread_std > std_pct25
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    spread, spread_mean, spread_std, z, std_pct25 = _compute_z(
        df_a, df_b, lookback, z_window
    )

    vol_ok = spread_std > std_pct25
    valid = z.notna() & std_pct25.notna()

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valid_vals = valid.values
    vol_ok_vals = vol_ok.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            # sin datos suficientes: no se opera esta barra
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i] and zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok_vals[i] and zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto