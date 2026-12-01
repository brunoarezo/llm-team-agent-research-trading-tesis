import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "atr_n": (5, 60, "int"),
    "hold_max": (10, 300, "int"),
}


def _prep(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return a, b, idx


def indicators(df_a, df_b, z_win, z_in, z_out, atr_n, hold_max):
    a, b, idx = _prep(df_a, df_b)

    log_ratio = np.log(a["close"] / b["close"])

    media = log_ratio.rolling(z_win, min_periods=z_win).mean()
    sigma = log_ratio.rolling(z_win, min_periods=z_win).std(ddof=0)
    z = (log_ratio - media) / sigma.replace(0.0, np.nan)

    # dispersion del residuo: variacion absoluta barra a barra del log-cociente,
    # suavizada como un "ATR" del propio spread (solo mira hacia atras)
    tr = log_ratio.diff().abs()
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # percentil historico causal del ATR: la ventana usada para el ranking
    # solo contiene barras pasadas hasta la actual, nunca futuras
    perc_win = max(z_win * 5, atr_n * 5)
    percentile_atr = atr.rolling(perc_win, min_periods=atr_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    filtro_dispersion = percentile_atr > 0.40

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "z": z,
            "atr_spread": atr,
            "percentile_atr": percentile_atr,
            "filtro_dispersion": filtro_dispersion,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, atr_n, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, atr_n, hold_max)
    idx = ind.index

    z = ind["z"]
    filtro = ind["filtro_dispersion"].fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 flat, 1 largo del spread, -1 corto del spread
    barra_entrada = -1

    z_vals = z.values
    filtro_vals = filtro.values

    for i in range(len(idx)):
        zt = z_vals[i]
        ft = bool(filtro_vals[i])

        if np.isnan(zt):
            continue

        if posicion == 0:
            if zt < -z_in and ft:
                entradas_largo.iloc[i] = True
                posicion = 1
                barra_entrada = i
            elif zt > z_in and ft:
                entradas_corto.iloc[i] = True
                posicion = -1
                barra_entrada = i

        elif posicion == 1:
            vencido = (i - barra_entrada) >= hold_max
            if zt >= -z_out or vencido:
                salidas_largo.iloc[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            vencido = (i - barra_entrada) >= hold_max
            if zt <= z_out or vencido:
                salidas_corto.iloc[i] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto