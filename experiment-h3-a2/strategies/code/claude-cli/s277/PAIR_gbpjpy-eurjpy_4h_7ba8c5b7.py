import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (10, 80, "int"),          # ventana para la media/desv. del log-cociente (z-score)
    "anchor_n": (50, 300, "int"),    # ventana del ancla de cociente medio (media móvil larga)
    "z_entry": (1.0, 3.0, "float"),  # umbral de entrada del z-score
    "z_exit": (0.0, 1.5, "float"),   # umbral de salida (retorno hacia la media)
    "hold_max": (5, 60, "int"),      # barras máximas en posición
}


def indicators(df_a, df_b, z_n, anchor_n, z_entry, z_exit, hold_max):
    # df_a = gbpjpy, df_b = eurjpy. Ambos comparten la pata yen; el cociente
    # aísla el bloque libra-euro.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    log_ratio = (log_a - log_b).rename("log_ratio")

    roll_mean = log_ratio.rolling(z_n, min_periods=z_n).mean()
    roll_std = log_ratio.rolling(z_n, min_periods=z_n).std()
    roll_std_safe = roll_std.replace(0.0, np.nan)

    zscore = (log_ratio - roll_mean) / roll_std_safe

    anchor_mean = log_ratio.rolling(anchor_n, min_periods=anchor_n).mean()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["zscore"] = zscore
    out["anchor_mean"] = anchor_mean
    out["entry_upper"] = z_entry
    out["entry_lower"] = -z_entry
    out["exit_upper"] = z_exit
    out["exit_lower"] = -z_exit
    return out


def generate_signals(df_a, df_b, z_n, anchor_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_n, anchor_n, z_entry, z_exit, hold_max)

    log_ratio = ind["log_ratio"]
    zscore = ind["zscore"]
    anchor_mean = ind["anchor_mean"]

    valid = zscore.notna() & anchor_mean.notna()

    # Spread barato: gbpjpy infravalorado frente a eurjpy (z-score muy bajo)
    # PERO el cociente sigue por encima de su ancla de largo plazo: es una
    # sacudida corta dentro de una tendencia sana, no una deriva estructural.
    raw_entries_long = valid & (zscore < -z_entry) & (log_ratio > anchor_mean)

    # Espejo: spread caro, gbpjpy sobrevalorado, y el cociente por debajo de
    # su ancla (evita vender en una subida estructural).
    raw_entries_short = valid & (zscore > z_entry) & (log_ratio < anchor_mean)

    idx = zscore.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = zscore.values
    raw_long_vals = raw_entries_long.values
    raw_short_vals = raw_entries_short.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        z = z_vals[i]
        z_is_nan = np.isnan(z)

        if position == 0:
            if not z_is_nan and raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif not z_is_nan and raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            crossed_back = (not z_is_nan) and (z >= -z_exit)
            timed_out = bars_in_position >= hold_max
            if crossed_back or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            crossed_back = (not z_is_nan) and (z <= z_exit)
            timed_out = bars_in_position >= hold_max
            if crossed_back or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short