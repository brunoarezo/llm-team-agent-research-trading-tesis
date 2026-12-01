import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Reversión del spread sp500-ndx tras dislocación de volatilidad
# relativa en barras de 4h.
#
# Spread = log(close_sp500) - log(close_ndx)
# z = (spread - media_movil(spread, n_z)) / desviacion_movil(spread, n_z)
#
# Filtro de rotación forzada: la dislocación solo se opera si la volatilidad
# realizada del ndx respecto a la del sp500 (vol_ndx / vol_sp500) supera su
# propia mediana de las últimas 250 barras. Eso separa un movimiento de beta
# compartida (filtro apagado) de un flujo de rotación entre índice amplio y
# tecnológico (filtro encendido), que es la dislocación que de verdad revierte.
#
# Largo del spread (comprar sp500, vender ndx): z < -z_in y filtro activo.
# Corto del spread (vender sp500, comprar ndx): z > +z_in y filtro activo.
# Salida: |z| < z_out, o tras hold_max barras desde la entrada.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_z": (10, 120, "int"),       # ventana de la media/desviación del spread
    "vol_n": (5, 60, "int"),       # ventana de volatilidad realizada por pata
    "z_in": (1.0, 3.0, "float"),   # umbral de entrada del z-score
    "z_out": (0.1, 1.5, "float"),  # umbral de salida del z-score
    "hold_max": (10, 120, "int"),  # barras máximas en posición
}

_VOL_RATIO_MEDIAN_WINDOW = 250  # ventana fija de referencia del filtro de rotación


def _compute_core(df_a, df_b, n_z, vol_n):
    """Componentes continuos comunes a indicators() y generate_signals()."""
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(n_z).mean()
    spread_std = spread.rolling(n_z).std()
    z = (spread - spread_mean) / spread_std

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()
    vol_a = ret_a.rolling(vol_n).std()
    vol_b = ret_b.rolling(vol_n).std()

    vol_ratio = vol_b / vol_a
    vol_ratio_median = vol_ratio.rolling(_VOL_RATIO_MEDIAN_WINDOW).median()
    rotation_filter = vol_ratio > vol_ratio_median

    return {
        "spread": spread,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "z": z,
        "vol_a": vol_a,
        "vol_b": vol_b,
        "vol_ratio": vol_ratio,
        "vol_ratio_median": vol_ratio_median,
        "rotation_filter": rotation_filter,
    }


def indicators(df_a, df_b, n_z, vol_n, z_in, z_out, hold_max):
    core = _compute_core(df_a, df_b, n_z, vol_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = core["spread"]
    out["spread_mean"] = core["spread_mean"]
    out["spread_std"] = core["spread_std"]
    out["z"] = core["z"]
    out["vol_a"] = core["vol_a"]
    out["vol_b"] = core["vol_b"]
    out["vol_ratio"] = core["vol_ratio"]
    out["vol_ratio_median"] = core["vol_ratio_median"]
    out["rotation_filter"] = core["rotation_filter"].astype(float)
    return out


def generate_signals(df_a, df_b, n_z, vol_n, z_in, z_out, hold_max):
    core = _compute_core(df_a, df_b, n_z, vol_n)
    z = core["z"]
    rotation_filter = core["rotation_filter"]

    idx = df_a.index
    n = len(idx)

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filt_vals = rotation_filter.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        zt = z_vals[i]
        filt = filt_vals[i]

        if np.isnan(zt) or (not isinstance(filt, (bool, np.bool_)) and pd.isna(filt)):
            continue

        if position == 0:
            if filt and zt < -z_in:
                long_entries.iat[i] = True
                position = 1
                entry_i = i
            elif filt and zt > z_in:
                short_entries.iat[i] = True
                position = -1
                entry_i = i
        elif position == 1:
            bars_held = i - entry_i
            if abs(zt) < z_out or bars_held >= hold_max:
                long_exits.iat[i] = True
                position = 0
                entry_i = -1
        elif position == -1:
            bars_held = i - entry_i
            if abs(zt) < z_out or bars_held >= hold_max:
                short_exits.iat[i] = True
                position = 0
                entry_i = -1

    return long_entries, long_exits, short_entries, short_exits