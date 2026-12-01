import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # lookback para media/desv del spread
    "entry_z": (1.0, 3.0, "float"),     # umbral de z-score para entrar
    "exit_z": (0.1, 1.0, "float"),      # umbral de z-score para salir por reversion
    "hold_max": (10, 200, "int"),       # barras maximas en posicion
    "regime_mult": (2.0, 8.0, "float"), # multiplicador de 'ventana' para la ventana de regimen
}


def _compute_core(df_a, df_b, ventana, entry_z, exit_z, hold_max, regime_mult):
    # df_a = gbpusd, df_b = eurusd (mismo orden que la lista de instrumentos)
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # beta fijo en 1: cobertura 50/50 naive, sin ajuste
    spread = log_a - log_b

    mean_s = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_s = spread.rolling(window=ventana, min_periods=ventana).std()
    std_s_safe = std_s.where(std_s > 0)

    z = (spread - mean_s) / std_s_safe

    regime_window = int(round(ventana * regime_mult))
    regime_window = max(regime_window, ventana)
    median_std = std_s.rolling(window=regime_window, min_periods=regime_window).median()

    regime_ok = std_s > median_std

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean_s": mean_s,
            "std_s": std_s,
            "z": z,
            "median_std": median_std,
            "regime_ok": regime_ok.astype(float),
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, regime_mult):
    return _compute_core(df_a, df_b, ventana, entry_z, exit_z, hold_max, regime_mult)


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, regime_mult):
    ind = _compute_core(df_a, df_b, ventana, entry_z, exit_z, hold_max, regime_mult)
    idx = ind.index

    z = ind["z"]
    regime_ok = ind["regime_ok"] > 0.5

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()

    for i in range(len(idx)):
        zt = z_vals[i]
        reg = regime_vals[i]

        if np.isnan(zt) or not reg:
            if position != 0:
                bars_held += 1
                if position == 1:
                    if bars_held >= hold_max:
                        exits_long.iloc[i] = True
                        position = 0
                        bars_held = 0
                else:
                    if bars_held >= hold_max:
                        exits_short.iloc[i] = True
                        position = 0
                        bars_held = 0
            continue

        if position == 0:
            if zt < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zt > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zt) < exit_z or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zt) < exit_z or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    # Realinear al indice original de df_a (barras fuera de la interseccion quedan en False)
    entries_long = entries_long.reindex(df_a.index, fill_value=False)
    exits_long = exits_long.reindex(df_a.index, fill_value=False)
    entries_short = entries_short.reindex(df_a.index, fill_value=False)
    exits_short = exits_short.reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short