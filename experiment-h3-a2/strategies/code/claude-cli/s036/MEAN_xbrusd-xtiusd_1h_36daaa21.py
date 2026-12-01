import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_bars": (20, 300, "int"),
    "vol_pctl_min": (10.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars, vol_pctl_min):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - spread_mean) / spread_std

    # Percentil móvil (histórico, no futuro) de la desviación típica del
    # spread sobre una ventana de ~6 meses (4200 barras en timeframe 1h).
    vol_window = 4200
    vol_min_periods = min(vol_window, max(ventana * 2, 100))
    vol_rank = spread_std.rolling(
        window=vol_window, min_periods=vol_min_periods
    ).rank(pct=True)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": z,
            "vol_rank": vol_rank,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_bars, vol_pctl_min):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_bars, vol_pctl_min)
    z = ind["zscore"]
    vol_rank = ind["vol_rank"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & vol_rank.notna()
    vol_ok = vol_rank >= (vol_pctl_min / 100.0)

    z_vals = z.values
    valid_vals = valid.values
    vol_ok_vals = vol_ok.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            # No hay datos suficientes: no se puede evaluar entrada/salida.
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i] and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok_vals[i] and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= max_bars:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= max_bars:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto