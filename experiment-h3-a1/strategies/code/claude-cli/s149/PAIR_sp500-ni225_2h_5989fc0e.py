import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "disp_mult": (0.5, 2.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _build_spread(df_a, df_b, ventana):
    # Unimos las marcas temporales de ambos mercados y rellenamos hacia
    # adelante con el último cierre disponible (sin usar información futura).
    idx = df_a.index.union(df_b.index).sort_values()
    a_close = df_a["close"].reindex(idx).ffill()
    b_close = df_b["close"].reindex(idx).ffill()
    valid = a_close.notna() & b_close.notna()

    log_a = np.log(a_close)
    log_b = np.log(b_close)
    s = (log_a - log_b).where(valid)

    mean_s = s.rolling(ventana, min_periods=ventana).mean()
    std_s = s.rolling(ventana, min_periods=ventana).std(ddof=0)
    return s, mean_s, std_s


def indicators(df_a, df_b, ventana, entry_z, exit_z, disp_mult, hold_max):
    s, mean_s, std_s = _build_spread(df_a, df_b, ventana)

    std_s_safe = std_s.replace(0.0, np.nan)
    z = (s - mean_s) / std_s_safe

    # Dispersion relativa: comparamos la desviación reciente del spread
    # frente a su propio nivel histórico (media móvil larga de esa
    # desviación), sin fijar un umbral absoluto arbitrario.
    disp_lookback = ventana * 3
    std_ref = std_s.rolling(disp_lookback, min_periods=disp_lookback).mean()
    disp_ratio = std_s / std_ref.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": s,
            "mean_spread": mean_s,
            "std_spread": std_s,
            "zscore": z,
            "disp_ratio": disp_ratio,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, disp_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, disp_mult, hold_max)
    idx = ind.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = ind["zscore"].to_numpy()
    disp_vals = ind["disp_ratio"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        di = disp_vals[i]
        if np.isnan(zi) or np.isnan(di):
            continue

        if position == 0:
            if zi < -entry_z and di > disp_mult:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z and di > disp_mult:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short