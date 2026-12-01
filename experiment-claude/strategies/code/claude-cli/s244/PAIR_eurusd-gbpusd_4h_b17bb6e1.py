import numpy as np
import pandas as pd

# Ventana fija (no parametro libre) para el percentil de volatilidad calma,
# tal como la describe la idea: "percentil de las ultimas 250 barras".
VOL_LOOKBACK = 250

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),     # ventana para media/desv. del spread log(eurusd/gbpusd)
    "z_entry": (1.0, 3.0, "float"),    # umbral de dislocacion para entrar
    "z_exit": (0.1, 1.0, "float"),     # umbral de cruce de la media para salir
    "calm_pct": (30.0, 70.0, "float"), # percentil maximo de vol. realizada de eurusd para considerar "calma"
    "hold_max": (5, 60, "int"),        # barras maximas en posicion antes de forzar salida
}


def _rolling_percentile(serie, lookback):
    """Percentil (0-100) del ultimo valor dentro de su propia ventana trailing.
    Usa solo datos pasados y presentes (ventana termina en la barra actual)."""

    def rank_last(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return 100.0 * np.mean(valid <= last)

    min_p = max(5, lookback // 5)
    return serie.rolling(window=lookback, min_periods=min_p).apply(rank_last, raw=True)


def indicators(df_a, df_b, ventana_z, z_entry, z_exit, calm_pct, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    # Spread relativo eurusd vs gbpusd (componente europeo aislado del dolar)
    log_spread = np.log(close_a) - np.log(close_b)
    mean_spread = log_spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    std_spread = log_spread.rolling(window=ventana_z, min_periods=ventana_z).std()
    std_spread_safe = std_spread.replace(0.0, np.nan)
    z = (log_spread - mean_spread) / std_spread_safe

    # Volatilidad realizada de eurusd (filtro de calma del dolar)
    ret_a = np.log(close_a).diff()
    realized_vol_a = ret_a.rolling(window=ventana_z, min_periods=ventana_z).std()
    vol_percentile = _rolling_percentile(realized_vol_a, VOL_LOOKBACK)
    calm = vol_percentile <= calm_pct

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z"] = z
    out["realized_vol_a"] = realized_vol_a
    out["vol_percentile"] = vol_percentile
    out["calm"] = calm
    return out


def generate_signals(df_a, df_b, ventana_z, z_entry, z_exit, calm_pct, hold_max):
    ind = indicators(df_a, df_b, ventana_z, z_entry, z_exit, calm_pct, hold_max)
    idx = ind.index

    raw_long = ((ind["z"] < -z_entry) & ind["calm"]).fillna(False)
    raw_short = ((ind["z"] > z_entry) & ind["calm"]).fillna(False)

    z_vals = ind["z"].values
    raw_long_vals = raw_long.values
    raw_short_vals = raw_short.values

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread (largo eurusd/corto gbpusd), -1 = corto spread
    entry_i = -1

    for i in range(n):
        zi = z_vals[i]
        if pos == 0:
            if raw_long_vals[i]:
                pos = 1
                entry_i = i
                entradas_largo[i] = True
            elif raw_short_vals[i]:
                pos = -1
                entry_i = i
                entradas_corto[i] = True
        elif pos == 1:
            cruce_medio = (not np.isnan(zi)) and (abs(zi) < z_exit)
            tiempo_agotado = (i - entry_i) >= hold_max
            if cruce_medio or tiempo_agotado:
                salidas_largo[i] = True
                pos = 0
                entry_i = -1
        elif pos == -1:
            cruce_medio = (not np.isnan(zi)) and (abs(zi) < z_exit)
            tiempo_agotado = (i - entry_i) >= hold_max
            if cruce_medio or tiempo_agotado:
                salidas_corto[i] = True
                pos = 0
                entry_i = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto