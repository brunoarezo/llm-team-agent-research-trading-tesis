import pandas as pd
import numpy as np

# --- Constantes de sesión, FIJAS y no optimizadas (según el diseño de la idea:
#     solo se elige entre "sesión asiática" y "sesión europea", nunca se ajusta
#     hora a hora). Horas en UTC.
ASIA_START_HOUR = 0    # inicio aproximado de la sesión de Tokio (UTC)
LONDON_OPEN_HOUR = 7   # apertura aproximada de Londres (UTC)

PARAM_SPACE = {
    "ventana": (24, 480, "int"),           # lookback (horas) para media/desv del spread
    "umbral_z": (1.0, 3.0, "float"),       # z-score que dispara la entrada
    "z_out": (0.1, 1.5, "float"),          # z-score al que se considera revertido
    "horas_post_londres": (1, 12, "int"),  # ventana de H barras tras apertura de Londres
    "hold_max": (10, 120, "int"),          # tope duro de barras en posición
}


def indicators(df_a, df_b, ventana, umbral_z, z_out, horas_post_londres, hold_max):
    # A = eurjpy, B = gbpjpy. Residuo = eurgbp implícito en log-espacio.
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    hour = pd.Series(idx.hour, index=idx)

    # Franja de baja liquidez del residuo (Asia / pre-Londres): única condición
    # horaria admitida, fija.
    asia_window = (hour >= ASIA_START_HOUR) & (hour < LONDON_OPEN_HOUR)

    # Última barra de la ventana de H horas tras la apertura de Londres:
    # si para entonces no revirtió, se fuerza el cierre.
    forced_close_hour = (LONDON_OPEN_HOUR + horas_post_londres - 1) % 24
    london_forced_bar = (hour == forced_close_hour)

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "hour": hour,
            "asia_window": asia_window,
            "london_forced_bar": london_forced_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_out, horas_post_londres, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_out, horas_post_londres, hold_max)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["zscore"].values
    asia_vals = ind["asia_window"].values
    forced_vals = ind["london_forced_bar"].values

    position = 0     # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if np.isnan(zi):
                continue
            if asia_vals[i] and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif asia_vals[i] and zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            revertido = (not np.isnan(zi)) and (abs(zi) < z_out)
            forzar_cierre = bool(forced_vals[i])
            tope_alcanzado = bars_held >= hold_max

            if revertido or forzar_cierre or tope_alcanzado:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto