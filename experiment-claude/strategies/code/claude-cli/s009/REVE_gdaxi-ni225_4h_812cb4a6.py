import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwindow": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _compute(df_a, df_b, zwindow):
    # Alinea ambos marcos sobre la unión de fechas y arrastra el último
    # cierre conocido (causal: nunca usa información futura).
    idx = df_a.index.union(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx).ffill()
    close_b = df_b["close"].reindex(idx).ffill()

    spread = np.log(close_a) - np.log(close_b)

    # Media y desviación de una ventana CERRADA que excluye la barra actual:
    # se calcula sobre las `zwindow` barras previas y se desplaza una barra.
    roll = spread.rolling(zwindow, min_periods=zwindow)
    mean = roll.mean().shift(1)
    std = roll.std().shift(1)
    std_safe = std.where(std > 0)

    zscore = (spread - mean) / std_safe

    # Filtro de régimen: la volatilidad reciente del spread debe superar su
    # propia mediana histórica (ventana derivada de zwindow, no es un
    # parámetro libre adicional) para operar solo cuando el spread está vivo.
    vol_window = max(int(zwindow * 3), 20)
    vol_ref = std.rolling(vol_window, min_periods=vol_window).median()
    regime_active = std > vol_ref

    return idx, spread, mean, std, zscore, vol_ref, regime_active


def indicators(df_a, df_b, zwindow, z_entry, z_exit, z_stop, max_hold):
    idx, spread, mean, std, zscore, vol_ref, regime_active = _compute(
        df_a, df_b, zwindow
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["vol_ref"] = vol_ref
    out["regime_active"] = regime_active
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["z_stop"] = z_stop
    out["max_hold"] = max_hold
    return out


def generate_signals(df_a, df_b, zwindow, z_entry, z_exit, z_stop, max_hold):
    idx, spread, mean, std, zscore, vol_ref, regime_active = _compute(
        df_a, df_b, zwindow
    )

    valid = zscore.notna() & vol_ref.notna()

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    regime_vals = regime_active.to_numpy()
    valid_vals = valid.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (largo A/corto B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue
        zi = z_vals[i]

        if position == 0:
            if regime_vals[i] and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif regime_vals[i] and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi > -z_exit or zi < -z_stop or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi < z_exit or zi > z_stop or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short