import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "speed_min": (0.2, 1.5, "float"),
    "exit_z": (0.1, 0.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_frame(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio.replace(0.0, np.nan)
    z_speed = (z - z.shift(3)).abs()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "z": z,
            "z_speed": z_speed,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, entry_z, speed_min, exit_z, hold_max):
    return _spread_frame(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, entry_z, speed_min, exit_z, hold_max):
    ind = _spread_frame(df_a, df_b, ventana)
    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = ind["z"].to_numpy()
    speed_vals = ind["z_speed"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        z_i = z_vals[i]
        speed_i = speed_vals[i]
        valido = np.isfinite(z_i) and np.isfinite(speed_i)

        if position == 0:
            if not valido:
                continue
            if z_i < -entry_z and speed_i > speed_min:
                position = 1
                bars_held = 0
                entradas_largo[i] = True
            elif z_i > entry_z and speed_i > speed_min:
                position = -1
                bars_held = 0
                entradas_corto[i] = True
        else:
            bars_held += 1
            cruzo_cero = valido and (
                (position == 1 and z_i >= -exit_z) or (position == -1 and z_i <= exit_z)
            )
            agoto_tiempo = bars_held >= hold_max

            if cruzo_cero or agoto_tiempo:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto