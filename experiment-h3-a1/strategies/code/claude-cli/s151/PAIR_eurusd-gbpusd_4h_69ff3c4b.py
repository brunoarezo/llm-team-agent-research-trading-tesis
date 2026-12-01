import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread EURUSD-GBPUSD por z-score del log-cociente en 4h
# con filtro de amplitud del residuo.
#
# s = log(close_eurusd) - log(close_gbpusd)   (proxy causal de eurgbp)
# z = (s - media_rodante(s)) / desv_rodante(s)
# Solo se opera cuando la desv. rodante de s supera su propia mediana
# reciente (vol_window): así se evita operar cuando el residuo está
# "dormido" y el recorrido esperado no cubre el doble spread.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "z_window": (20, 200, "int"),      # ventana para media/desv. rodante del log-cociente
    "entry_z": (1.0, 3.0, "float"),    # umbral de |z| para entrar
    "exit_z": (0.0, 1.5, "float"),     # umbral de |z| para salir por reversión
    "hold_max": (5, 120, "int"),       # barras 4h máximas en la operación
    "vol_window": (100, 400, "int"),   # ventana de la mediana de amplitud del residuo
}


def indicators(df_a, df_b, z_window, entry_z, exit_z, hold_max, vol_window):
    """
    df_a = eurusd, df_b = gbpusd (mismo índice de fecha en 4h).
    Devuelve el spread, su media/desv. rodante, el z-score y el filtro
    de amplitud, todo calculado únicamente con información hasta la
    barra actual (sin desplazamientos hacia adelante ni estadísticos
    sobre la serie completa).
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b

    roll_mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    roll_std = spread.rolling(window=z_window, min_periods=z_window).std()

    zscore = (spread - roll_mean) / roll_std

    # Mediana rodante (causal) de la propia desviación típica: mide si el
    # residuo tiene "amplitud" suficiente en el momento actual comparado
    # con su historia reciente.
    min_p = max(5, vol_window // 4)
    std_median = roll_std.rolling(window=vol_window, min_periods=min_p).median()

    wide_enough = roll_std > std_median

    out = pd.DataFrame(
        {
            "spread": spread,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "zscore": zscore,
            "std_median": std_median,
            "wide_enough": wide_enough,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, hold_max, vol_window):
    """
    Largo del spread (comprar eurusd, vender gbpusd) cuando el log-cociente
    está barato (z < -entry_z) y el residuo tiene amplitud suficiente.
    Corto del spread (vender eurusd, comprar gbpusd) en el caso simétrico.
    Salida por reversión (|z| < exit_z) o por tiempo máximo en posición
    (hold_max barras), lo que ocurra primero.
    """
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, hold_max, vol_window)
    z = ind["zscore"]
    wide = ind["wide_enough"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    z_vals = z.values
    wide_vals = wide.values

    for i in range(n):
        zi = z_vals[i]
        if pd.isna(zi):
            continue
        wi = bool(wide_vals[i])

        if position == 0:
            if wi and zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif wi and zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if abs(zi) < exit_z or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short