import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "max_hold": (5, 60, "int"),
    "min_vol_pct": (0.0, 0.9, "float"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, max_hold, min_vol_pct):
    # log-ratio de las dos patas (usdcad / usdchf): cancela el componente
    # dólar común y deja el diferencial CAD-CHF.
    log_ratio = np.log(df_a["close"] / df_b["close"])

    media = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    sigma = log_ratio.rolling(window=z_win, min_periods=z_win).std()
    z = (log_ratio - media) / sigma

    # Exigencia de amplitud mínima del residuo: la volatilidad actual del
    # log-ratio (sigma) debe superar un percentil (min_vol_pct) de su propia
    # historia reciente (z_win*4 barras), usando solo datos pasados.
    vol_hist_win = int(z_win) * 4
    vol_umbral = sigma.rolling(window=vol_hist_win, min_periods=vol_hist_win).quantile(
        min_vol_pct
    )
    vol_ok = (sigma > vol_umbral).astype(float)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "z": z,
            "vol_umbral": vol_umbral,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, max_hold, min_vol_pct):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, max_hold, min_vol_pct)

    z_vals = ind["z"].to_numpy()
    vol_vals = ind["vol_ok"].to_numpy()
    n = len(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido = np.isfinite(zi)
        vol_ok_i = vol_vals[i] > 0.5

        if posicion == 1:
            barras_en_pos += 1
            reversion = z_valido and abs(zi) < z_exit
            timeout = barras_en_pos >= max_hold
            if reversion or timeout:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            reversion = z_valido and abs(zi) < z_exit
            timeout = barras_en_pos >= max_hold
            if reversion or timeout:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        else:
            if z_valido and vol_ok_i:
                if zi < -z_entry:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entry:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )