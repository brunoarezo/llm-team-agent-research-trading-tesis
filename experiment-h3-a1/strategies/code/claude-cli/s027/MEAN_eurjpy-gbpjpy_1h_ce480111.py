import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),        # ventana para media y desviación del spread
    "umbral_z": (1.0, 3.0, "float"),    # z-score que dispara la entrada (k)
    "z_salida": (0.1, 0.8, "float"),    # |z| por debajo del cual se cierra por reversión
    "max_hold": (10, 200, "int"),       # barras máximas en posición
    "vol_percentil": (0.70, 0.95, "float"),  # percentil máximo permitido de la vol. del spread
}

_VOL_LOOKBACK = 500  # ventana histórica fija para el percentil de volatilidad del spread


def _spread_series(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std
    return spread, spread_mean, spread_std, zscore


def _vol_rank(spread_std):
    min_p = max(20, _VOL_LOOKBACK // 5)

    def _rank_last(window):
        last = window[-1]
        if np.isnan(last):
            return np.nan
        valid = window[~np.isnan(window)]
        if valid.size == 0:
            return np.nan
        return (valid <= last).mean()

    return spread_std.rolling(_VOL_LOOKBACK, min_periods=min_p).apply(_rank_last, raw=True)


def indicators(df_a, df_b, ventana, umbral_z, z_salida, max_hold, vol_percentil):
    spread, spread_mean, spread_std, zscore = _spread_series(df_a, df_b, ventana)
    vol_rank = _vol_rank(spread_std)
    return pd.DataFrame({
        "spread": spread,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "zscore": zscore,
        "vol_rank": vol_rank,
    })


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, max_hold, vol_percentil):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, max_hold, vol_percentil)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["zscore"].values
    vol_rank = ind["vol_rank"].values
    stop_k = umbral_z + 2.0

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        vri = vol_rank[i]
        if np.isnan(zi):
            continue

        if position == 0:
            filtro_vol = (not np.isnan(vri)) and (vri < vol_percentil)
            if filtro_vol and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
                continue
            if filtro_vol and zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
                continue
        else:
            bars_held += 1
            salir = False
            if abs(zi) < z_salida:
                salir = True
            elif bars_held >= max_hold:
                salir = True
            elif abs(zi) > stop_k:
                salir = True
            if salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto