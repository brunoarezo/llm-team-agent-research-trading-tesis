import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    # df_a = usdcad, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = (log_a - log_b).rename("spread")
    spread.index = df_a.index

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    idx = ind.index
    n = len(idx)

    # Copia explícita a numpy solo para lectura secuencial (evita cualquier
    # array de solo lectura proveniente de vistas internas de pandas).
    z_arr = ind["z"].to_numpy(dtype=float, copy=True)

    long_entry = pd.Series(False, index=idx, dtype=bool)
    long_exit = pd.Series(False, index=idx, dtype=bool)
    short_entry = pd.Series(False, index=idx, dtype=bool)
    short_exit = pd.Series(False, index=idx, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0
    z_prev = np.nan

    for i in range(n):
        z_t = z_arr[i]

        if np.isnan(z_t) or np.isnan(z_prev):
            z_prev = z_t
            continue

        if position == 0:
            # Spread barato y dejando de extenderse: comprar usdcad, vender usdchf
            if (z_t < -z_entrada) and (z_t > z_prev):
                long_entry.iat[i] = True
                position = 1
                bars_in_trade = 0
            # Spread caro y dejando de extenderse: vender usdcad, comprar usdchf
            elif (z_t > z_entrada) and (z_t < z_prev):
                short_entry.iat[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            revertido = abs(z_t) < z_salida
            tiempo_agotado = bars_in_trade >= hold_max

            if position == 1 and (revertido or tiempo_agotado):
                long_exit.iat[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (revertido or tiempo_agotado):
                short_exit.iat[i] = True
                position = 0
                bars_in_trade = 0

        z_prev = z_t

    return long_entry, long_exit, short_entry, short_exit