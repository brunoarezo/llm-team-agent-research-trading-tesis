import numpy as np
import pandas as pd

# Estrategia: reversión del spread usdchf - usdjpy (proxy franco/yen) hacia
# una mediana móvil ("ancla"), con filtro de estacionariedad sobre la deriva
# del ancla y salida por reversión o por tiempo máximo en posición.

PARAM_SPACE = {
    "anchor_bars": (20, 200, "int"),   # ventana de la mediana ancla y de su desviación
    "entry_z": (1.0, 3.0, "float"),    # umbral de entrada en desviaciones típicas
    "exit_z": (0.1, 0.75, "float"),    # umbral de salida por reversión al ancla
    "drift_k": (0.1, 2.0, "float"),    # tolerancia de deriva del ancla (filtro de estacionariedad)
    "hold_max": (5, 60, "int"),        # barras máximas en posición
}


def indicators(df_a, df_b, anchor_bars, entry_z, exit_z, drift_k, hold_max):
    """
    df_a = usdchf, df_b = usdjpy (mismo índice temporal).

    Devuelve el spread log(usdchf) - log(usdjpy), su ancla (mediana móvil),
    la desviación típica del residuo, el z-score y el indicador de deriva
    del ancla usado como filtro de estacionariedad. Todo calculado solo con
    información hasta la barra actual (rolling, sin center, sin shift negativo).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    # Ancla = mediana móvil de r sobre anchor_bars barras cerradas
    anchor = r.rolling(window=anchor_bars, min_periods=anchor_bars).median()

    resid = r - anchor
    spread_std = resid.rolling(window=anchor_bars, min_periods=anchor_bars).std()

    zscore = resid / spread_std

    # Deriva del ancla: distancia respecto al valor del ancla anchor_bars barras atrás
    anchor_lag = anchor.shift(anchor_bars)
    anchor_drift = (anchor - anchor_lag).abs()

    stationary = anchor_drift < (drift_k * spread_std)

    out = pd.DataFrame(
        {
            "r": r,
            "anchor": anchor,
            "resid": resid,
            "spread_std": spread_std,
            "zscore": zscore,
            "anchor_drift": anchor_drift,
            "stationary": stationary,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, anchor_bars, entry_z, exit_z, drift_k, hold_max):
    ind = indicators(df_a, df_b, anchor_bars, entry_z, exit_z, drift_k, hold_max)

    idx = ind.index
    n = len(idx)

    z = ind["zscore"].to_numpy()
    stationary = ind["stationary"].to_numpy(dtype=bool)
    valid = ind["zscore"].notna().to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        if not valid[i]:
            continue

        zi = z[i]

        if position == 0:
            if stationary[i] and zi < -entry_z:
                position = 1
                entry_bar = i
                entries_long[i] = True
            elif stationary[i] and zi > entry_z:
                position = -1
                entry_bar = i
                entries_short[i] = True

        elif position == 1:
            bars_held = i - entry_bar
            if abs(zi) < exit_z or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if abs(zi) < exit_z or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                entry_bar = -1

    return (
        pd.Series(entries_long, index=idx, name="entries_long"),
        pd.Series(exits_long, index=idx, name="exits_long"),
        pd.Series(entries_short, index=idx, name="entries_short"),
        pd.Series(exits_short, index=idx, name="exits_short"),
    )