import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 120, "int"),
    "vol_n": (5, 40, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_bars": (10, 80, "int"),
}


def indicators(df_a, df_b, z_n, vol_n, z_in, z_out, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    log_spread = log_a - log_b

    spread_mean = log_spread.rolling(z_n, min_periods=z_n).mean()
    spread_std = log_spread.rolling(z_n, min_periods=z_n).std()

    zscore = (log_spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Volatilidad realizada del residuo (retornos del propio spread), ventana corta.
    spread_ret = log_spread.diff()
    realized_vol = spread_ret.rolling(vol_n, min_periods=vol_n).std()
    # Mediana histórica de esa volatilidad, sobre la misma ventana larga del z-score,
    # para juzgar si la dislocación actual va acompañada de actividad real.
    vol_median = realized_vol.rolling(z_n, min_periods=z_n).median()
    vol_active = realized_vol > vol_median

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_active": vol_active.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, vol_n, z_in, z_out, hold_bars):
    ind = indicators(df_a, df_b, z_n, vol_n, z_in, z_out, hold_bars)
    idx = ind.index

    z = ind["zscore"]
    vol_active = ind["vol_active"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = None

    z_vals = z.to_numpy()
    va_vals = vol_active.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        vai = va_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in and vai:
                entradas_largo.iat[i] = True
                position = 1
                entry_bar = i
            elif zi > z_in and vai:
                entradas_corto.iat[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if zi >= -z_out or bars_held >= hold_bars:
                salidas_largo.iat[i] = True
                position = 0
                entry_bar = None

        elif position == -1:
            bars_held = i - entry_bar
            if zi <= z_out or bars_held >= hold_bars:
                salidas_corto.iat[i] = True
                position = 0
                entry_bar = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto