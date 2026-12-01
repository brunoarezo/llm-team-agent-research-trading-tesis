import pandas as pd
import numpy as np

# Ventanas horarias (UTC) de baja cobertura de libro y de reapertura de sesión completa.
# No son parámetros libres: son la fricción estructural del mecanismo (asincronía de
# sesiones ICE Europa / NYMEX), fija por calendario, no algo a calibrar por barrido.
LOW_LIQ_HOURS_UTC = {21, 22, 23, 0, 1, 2}   # tramo posterior al cierre ICE Europa + asiático temprano
FULL_SESSION_REOPEN_HOUR_UTC = 7            # apertura europea: ambos libros vuelven a estar poblados

PARAM_SPACE = {
    "n_ref": (48, 150, "int"),     # ventana de referencia de sesión completa (~96 barras = 1 día)
    "n_norm": (10, 60, "int"),     # ventana de normalización del desvío del residuo
    "z_in": (1.0, 3.0, "float"),   # umbral de entrada sobre z_t
    "z_out": (0.1, 1.2, "float"),  # umbral de salida por reversión sobre z_t
    "hold_max": (4, 40, "int"),    # máximo de barras en posición
}


def _common_frame(df_a, df_b):
    idx = df_a.index.intersection(df_b.index, sort=False)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return idx, a, b


def indicators(df_a, df_b, n_ref, n_norm, z_in, z_out, hold_max):
    idx, a, b = _common_frame(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    r = log_a - log_b

    ref_mean = r.rolling(window=int(n_ref), min_periods=int(n_ref)).mean()
    d = r - ref_mean
    d_std = d.rolling(window=int(n_norm), min_periods=int(n_norm)).std()
    z = d / d_std.replace(0.0, np.nan)

    hour = pd.Series(idx.hour, index=idx)
    minute = pd.Series(idx.minute, index=idx)

    low_liq = hour.isin(LOW_LIQ_HOURS_UTC)
    reopen_bar = (hour == FULL_SESSION_REOPEN_HOUR_UTC) & (minute == 0)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["ref_mean"] = ref_mean
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = z
    out["low_liq"] = low_liq
    out["reopen_bar"] = reopen_bar
    return out


def generate_signals(df_a, df_b, n_ref, n_norm, z_in, z_out, hold_max):
    idx, a, b = _common_frame(df_a, df_b)
    ind = indicators(df_a, df_b, n_ref, n_norm, z_in, z_out, hold_max)

    z = ind["z"]
    low_liq = ind["low_liq"]
    reopen_bar = ind["reopen_bar"]

    entradas_largo = (low_liq & (z < -float(z_in))).fillna(False)
    entradas_corto = (low_liq & (z > float(z_in))).fillna(False)

    # Bars mantenidas desde la última entrada, por lado, sin usar información futura:
    # se cuenta hacia adelante desde cada entrada usando la agrupación acumulada.
    grp_long = entradas_largo.cumsum()
    bars_since_long = entradas_largo.groupby(grp_long).cumcount()

    grp_short = entradas_corto.cumsum()
    bars_since_short = entradas_corto.groupby(grp_short).cumcount()

    reversion = z.abs() <= float(z_out)

    salidas_largo = (reversion | reopen_bar | (bars_since_long >= int(hold_max))).fillna(False)
    salidas_corto = (reversion | reopen_bar | (bars_since_short >= int(hold_max))).fillna(False)

    entradas_largo = entradas_largo.reindex(idx, fill_value=False).astype(bool)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False).astype(bool)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False).astype(bool)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto