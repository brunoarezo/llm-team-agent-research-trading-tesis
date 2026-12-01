import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.0, 1.5, "float"),
    "hold_max": (10, 240, "int"),
    "vol_pct_max": (0.50, 0.95, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max, vol_pct_max):
    # df_a = audusd, df_b = usdcad. log(audusd)+log(usdcad) = log(AUD/CAD),
    # ya que el USD se cancela en la composicion de las dos cotizaciones.
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_spread = np.log(close_a) + np.log(close_b)

    spread_mean = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = log_spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (log_spread - spread_mean) / spread_std

    # Percentil de la volatilidad movil dentro de su propia historia reciente,
    # usando solo barras pasadas y la actual (ventana trailing, sin lookahead).
    vol_n = ventana * 3

    def _pct_rank_trailing(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        return np.sum(x <= last) / len(x)

    vol_percentile = spread_std.rolling(window=vol_n, min_periods=vol_n).apply(
        _pct_rank_trailing, raw=True
    )

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_percentile": vol_percentile,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, hold_max, vol_pct_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, hold_max, vol_pct_max)

    z = ind["zscore"]
    z_prev = z.shift(1)
    vol_pct = ind["vol_percentile"]

    # Primer cruce hacia zona barata/cara, filtrado por no estar en vol extrema.
    entry_long_trig = (z < -umbral_z) & (z_prev >= -umbral_z) & (vol_pct <= vol_pct_max)
    entry_short_trig = (z > umbral_z) & (z_prev <= umbral_z) & (vol_pct <= vol_pct_max)

    # Reversion hacia la media: cruce de vuelta por encima/debajo del umbral de salida.
    exit_long_trig = (z > -salida_z) & (z_prev <= -salida_z)
    exit_short_trig = (z < salida_z) & (z_prev >= salida_z)

    entry_long_trig = entry_long_trig.fillna(False).to_numpy()
    entry_short_trig = entry_short_trig.fillna(False).to_numpy()
    exit_long_trig = exit_long_trig.fillna(False).to_numpy()
    exit_short_trig = exit_short_trig.fillna(False).to_numpy()

    n = len(z)
    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        if position == 0:
            if entry_long_trig[i]:
                position = 1
                bars_in_position = 0
                out_entradas_largo[i] = True
            elif entry_short_trig[i]:
                position = -1
                bars_in_position = 0
                out_entradas_corto[i] = True
        elif position == 1:
            bars_in_position += 1
            if exit_long_trig[i] or bars_in_position >= hold_max:
                out_salidas_largo[i] = True
                position = 0
        elif position == -1:
            bars_in_position += 1
            if exit_short_trig[i] or bars_in_position >= hold_max:
                out_salidas_corto[i] = True
                position = 0

    idx = z.index
    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto