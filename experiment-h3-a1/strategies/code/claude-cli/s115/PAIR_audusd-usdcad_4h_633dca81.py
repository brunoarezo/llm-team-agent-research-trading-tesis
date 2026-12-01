import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    # df_a = audusd, df_b = usdcad
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # usdcad cotiza al revés que audusd frente al dólar, por eso se SUMAN
    # los log-precios: ambos términos representan "dólar débil / dólar fuerte"
    # en la misma dirección y el residuo cancela el factor dólar común.
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media) / sigma
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    z = ind["zscore"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_values = z.to_numpy()

    for i in range(n):
        zt = z_values[i]
        if math.isnan(zt):
            continue

        if position == 0:
            if zt < -z_in:
                entries_long.iat[i] = True
                position = 1
                bars_in_trade = 0
            elif zt > z_in:
                entries_short.iat[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if abs(zt) < z_out or bars_in_trade >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if abs(zt) < z_out or bars_in_trade >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short