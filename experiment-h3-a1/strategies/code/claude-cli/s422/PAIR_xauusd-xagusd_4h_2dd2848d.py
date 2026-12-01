import pandas as pd
import numpy as np
import math

# ======================================================================
# Reversión del ratio oro-plata tras dislocación rápida
# ======================================================================
#
# Par: xauusd (A) / xagusd (B)
# Spread: s = log(close_A) - log(close_B)  (log del ratio oro/plata)
#
# "Largo el spread" = comprar oro, vender plata (apostando a que el ratio
#   sube de nuevo, es decir que el spread estaba demasiado BARATO).
# "Corto el spread" = vender oro, comprar plata (el spread estaba demasiado
#   CARO).
#
# La señal exige dos condiciones simultáneas:
#   1) Cruce de banda de z-score (no permanencia): la dislocación se acaba
#      de producir en esta barra.
#   2) Velocidad: el z-score se ha movido más de vel_min en las últimas
#      vel_bars barras, lo que indica flujo forzado/apalancado y no una
#      deriva lenta de régimen.
#
# Salidas: reversión hacia el centro (|z| < z_salida), hold máximo
# (hold_max barras, fijo) o stop por rotura de régimen (|z| > z_stop, fijo).
# hold_max y z_stop se fijan en el punto medio de los rangos sugeridos por
# la idea para no exceder el límite de 5 parámetros libres; siguen
# determinando las salidas, solo que no se exponen como parámetros a
# optimizar.
# ======================================================================

PARAM_SPACE = {
    "lookback": (40, 220, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "vel_bars": (4, 20, "float"),
    "vel_min": (0.6, 2.5, "float"),
    "z_salida": (0.2, 1.0, "float"),
}

# Constantes fijas (dentro de los rangos sugeridos por la idea), no tuneables
_HOLD_MAX = 35.0
_Z_STOP = 4.0


def indicators(df_a, df_b, lookback, z_entrada, vel_bars, vel_min, z_salida):
    lookback = int(round(lookback))
    vel_bars = int(round(vel_bars))

    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(lookback, min_periods=lookback).mean()
    std = log_spread.rolling(lookback, min_periods=lookback).std()

    zscore = (log_spread - mean) / std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    zscore_prev = zscore.shift(1)
    zscore_lag_vel = zscore.shift(vel_bars)
    velocity = zscore - zscore_lag_vel
    abs_velocity = velocity.abs()

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "zscore_prev": zscore_prev,
            "velocity": velocity,
            "abs_velocity": abs_velocity,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, vel_bars, vel_min, z_salida):
    ind = indicators(df_a, df_b, lookback, z_entrada, vel_bars, vel_min, z_salida)
    idx = ind.index

    z = ind["zscore"]
    z_prev = ind["zscore_prev"]
    abs_vel = ind["abs_velocity"]

    valid = z.notna() & z_prev.notna() & abs_vel.notna()

    # Condiciones de cruce de banda (no permanencia dentro de ella)
    cross_down = (z < -z_entrada) & (z_prev >= -z_entrada)
    cross_up = (z > z_entrada) & (z_prev <= z_entrada)

    fast_move = abs_vel > vel_min

    raw_entry_long = valid & cross_down & fast_move   # spread barato -> largo
    raw_entry_short = valid & cross_up & fast_move     # spread caro -> corto

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    in_long = False
    in_short = False
    bars_in_trade = 0

    z_vals = z.to_numpy()
    rel_long = raw_entry_long.to_numpy()
    rel_short = raw_entry_short.to_numpy()
    valid_arr = valid.to_numpy()

    e_long = np.zeros(len(idx), dtype=bool)
    x_long = np.zeros(len(idx), dtype=bool)
    e_short = np.zeros(len(idx), dtype=bool)
    x_short = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        has_z = valid_arr[i] and not math.isnan(zi)

        if in_long:
            bars_in_trade += 1
            should_exit = False
            if has_z:
                if abs(zi) < z_salida:
                    should_exit = True
                elif abs(zi) > _Z_STOP:
                    should_exit = True
            if bars_in_trade >= _HOLD_MAX:
                should_exit = True
            if should_exit:
                x_long[i] = True
                in_long = False
                bars_in_trade = 0

        elif in_short:
            bars_in_trade += 1
            should_exit = False
            if has_z:
                if abs(zi) < z_salida:
                    should_exit = True
                elif abs(zi) > _Z_STOP:
                    should_exit = True
            if bars_in_trade >= _HOLD_MAX:
                should_exit = True
            if should_exit:
                x_short[i] = True
                in_short = False
                bars_in_trade = 0

        else:
            if rel_long[i]:
                e_long[i] = True
                in_long = True
                bars_in_trade = 0
            elif rel_short[i]:
                e_short[i] = True
                in_short = True
                bars_in_trade = 0

    entries_long = pd.Series(e_long, index=idx)
    exits_long = pd.Series(x_long, index=idx)
    entries_short = pd.Series(e_short, index=idx)
    exits_short = pd.Series(x_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short