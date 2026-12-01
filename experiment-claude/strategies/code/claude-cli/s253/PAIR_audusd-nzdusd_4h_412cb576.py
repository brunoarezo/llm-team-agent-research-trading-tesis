import pandas as pd
import numpy as np

# Barras por año en timeframe 4h (6 barras/día * 365 días).
# Se usa como ventana fija para el filtro de régimen de volatilidad
# ("mediana de un año"); no es un parámetro libre porque solo fija
# la escala temporal del filtro, no una decisión de entrada/salida.
BARS_PER_YEAR = 6 * 365

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),      # ventana de la media/desv. del spread (log-ratio)
    "z_in": (1.0, 3.0, "float"),   # umbral de z-score para entrar (spread "barato"/"caro")
    "z_out": (0.0, 1.5, "float"),  # umbral de z-score para cerrar (0 = vuelta a la media)
    "n_vol": (10, 60, "int"),      # ventana de volatilidad realizada del spread
    "hold_max": (10, 120, "int"),  # barras máximas en posición antes de forzar el cierre
}


def indicators(df_a, df_b, n_ma, z_in, z_out, n_vol, hold_max):
    # Alinea B al índice de A (mismas barras cerradas).
    b = df_b.reindex(df_a.index)

    log_a = np.log(df_a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b  # cociente log(A) - log(B)

    mean = spread.rolling(window=n_ma, min_periods=n_ma).mean()
    std = spread.rolling(window=n_ma, min_periods=n_ma).std()
    zscore = (spread - mean) / std

    # Volatilidad realizada del spread (variación bar a bar).
    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(window=n_vol, min_periods=n_vol).std()

    # Mediana de esa volatilidad realizada sobre ~1 año de barras cerradas,
    # solo con datos pasados (rolling estándar, sin center).
    vol_median = realized_vol.rolling(
        window=BARS_PER_YEAR, min_periods=max(n_vol * 5, n_ma)
    ).median()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    return out


def generate_signals(df_a, df_b, n_ma, z_in, z_out, n_vol, hold_max):
    ind = indicators(df_a, df_b, n_ma, z_in, z_out, n_vol, hold_max)

    idx = df_a.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = ind["zscore"].to_numpy()
    rv_vals = ind["realized_vol"].to_numpy()
    vm_vals = ind["vol_median"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            continue

        rv = rv_vals[i]
        vm = vm_vals[i]
        vol_ok = (not np.isnan(rv)) and (not np.isnan(vm)) and (rv < vm)

        if position == 0:
            if vol_ok and z < -z_in:
                long_entries.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif vol_ok and z > z_in:
                short_entries.iloc[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if z >= -z_out or bars_in_trade >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if z <= z_out or bars_in_trade >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return long_entries, long_exits, short_entries, short_exits