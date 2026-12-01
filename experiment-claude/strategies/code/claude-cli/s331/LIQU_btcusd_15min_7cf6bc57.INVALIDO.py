import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "recover_frac": (0.5, 0.85, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, vol_window, k_sigma, recover_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno log de la barra actual
    r = np.log(close / close.shift(1))

    # Volatilidad de referencia: desviación estándar de r sobre las
    # 'vol_window' barras ANTERIORES a t (excluye la barra actual mediante
    # el shift(1) posterior al rolling).
    sigma = r.rolling(window=vol_window, min_periods=vol_window).std()
    sigma = sigma.shift(1)

    rng = high - low
    rng_safe = rng.where(rng > 0, np.nan)

    # Posición del cierre dentro de su propio rango intrabarra:
    # 0 = cerró en el low, 1 = cerró en el high.
    close_pos = (close - low) / rng_safe

    umbral_caida = -k_sigma * sigma

    out = pd.DataFrame(
        {
            "r": r,
            "sigma": sigma,
            "rng": rng,
            "close_pos": close_pos,
            "umbral_caida": umbral_caida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, k_sigma, recover_frac, hold_max):
    ind = indicators(df, vol_window, k_sigma, recover_frac, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    r = ind["r"].to_numpy()
    sigma = ind["sigma"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            if close[t] > entry_high:
                exits.iat[t] = True
                in_position = False
            elif close[t] < entry_low:
                exits.iat[t] = True
                in_position = False
            elif bars_held >= hold_max:
                exits.iat[t] = True
                in_position = False
        else:
            r_t = r[t]
            sigma_t = sigma[t]
            cp_t = close_pos[t]

            if (
                not np.isnan(r_t)
                and not np.isnan(sigma_t)
                and not np.isnan(cp_t)
                and sigma_t > 0
            ):
                cond_desplome = r_t <= -k_sigma * sigma_t
                cond_absorcion = cp_t >= recover_frac

                if cond_desplome and cond_absorcion:
                    entries.iat[t] = True
                    in_position = True
                    entry_high = high[t]
                    entry_low = low[t]
                    bars_held = 0

    return entries, exits