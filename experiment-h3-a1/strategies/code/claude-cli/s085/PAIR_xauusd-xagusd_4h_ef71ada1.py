import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Reversión del spread oro-plata anclada a media de régimen (largo plazo)
# con filtro de dislocación rápida (pocas barras) para aislar el componente
# de flujo especulativo en plata, evitando confundirlo con la deriva
# estructural de la ratio oro/plata.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ma_largo": (100, 600, "int"),     # ventana larga de régimen (media/desv del log-ratio)
    "z_in": (1.0, 3.0, "float"),       # umbral de dislocación (en desv. de régimen) para entrar
    "z_out": (0.0, 1.5, "float"),      # umbral de reversión hacia cero para salir
    "fast_n": (2, 20, "int"),          # nº de barras para medir el cambio "rápido" del log-ratio
    "fast_mult": (0.3, 2.5, "float"),  # magnitud mínima del cambio rápido (en desv. de régimen)
}


def _log_ratio_stats(df_a, df_b, ma_largo):
    """Alinea las dos series y calcula el log-ratio con su media/desv. de régimen."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)

    mean_lr = log_ratio.rolling(window=ma_largo, min_periods=ma_largo).mean()
    std_lr = log_ratio.rolling(window=ma_largo, min_periods=ma_largo).std()

    return log_ratio, mean_lr, std_lr


def indicators(df_a, df_b, ma_largo, z_in, z_out, fast_n, fast_mult):
    log_ratio, mean_lr, std_lr = _log_ratio_stats(df_a, df_b, ma_largo)

    z = (log_ratio - mean_lr) / std_lr

    # Cambio del log-ratio en las últimas fast_n barras (solo pasado: shift positivo).
    fast_change = log_ratio - log_ratio.shift(fast_n)
    # Normalizado por la desviación de régimen para comparar magnitudes entre épocas.
    fast_z = fast_change / std_lr

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean_lr": mean_lr,
            "std_lr": std_lr,
            "z": z,
            "fast_change": fast_change,
            "fast_z": fast_z,
        },
        index=log_ratio.index,
    )
    return out


def generate_signals(df_a, df_b, ma_largo, z_in, z_out, fast_n, fast_mult):
    ind = indicators(df_a, df_b, ma_largo, z_in, z_out, fast_n, fast_mult)
    z = ind["z"]
    fast_z = ind["fast_z"]
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    # Tope temporal de mantenimiento derivado de la propia ventana de régimen:
    # no tiene sentido sostener la posición mucho más allá de una fracción
    # del horizonte usado para definir "barato/caro".
    hold_max = max(10, ma_largo // 4)

    z_vals = z.to_numpy()
    fz_vals = fast_z.to_numpy()

    in_long = False
    in_short = False
    bars_since_entry = 0

    for i in range(len(idx)):
        zt = z_vals[i]
        fzt = fz_vals[i]
        valid = not (math.isnan(zt) or math.isnan(fzt))

        if in_long:
            bars_since_entry += 1
            if zt >= -z_out or bars_since_entry >= hold_max:
                exits_long.iloc[i] = True
                in_long = False
                bars_since_entry = 0
            continue

        if in_short:
            bars_since_entry += 1
            if zt <= z_out or bars_since_entry >= hold_max:
                exits_short.iloc[i] = True
                in_short = False
                bars_since_entry = 0
            continue

        if not valid:
            continue

        cheap = (zt < -z_in) and (fzt < -fast_mult)
        expensive = (zt > z_in) and (fzt > fast_mult)

        if cheap and not expensive:
            entries_long.iloc[i] = True
            in_long = True
            bars_since_entry = 0
        elif expensive and not cheap:
            entries_short.iloc[i] = True
            in_short = True
            bars_since_entry = 0

    return entries_long, exits_long, entries_short, exits_short