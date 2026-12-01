import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_window": (20, 200, "int"),
    "k": (3, 40, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, beta_window, k, z_entry, z_exit, hold_max):
    # df_a = xagusd, df_b = xauusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a).diff()
    r_b = np.log(close_b).diff()

    cov_ab = r_a.rolling(beta_window).cov(r_b)
    var_b = r_b.rolling(beta_window).var()

    beta = cov_ab / var_b
    beta = beta.replace([np.inf, -np.inf], np.nan)

    # residuo de la plata que no explica el movimiento común del oro
    e = r_a - beta * r_b

    # acumulado de residuos en ventana corta k (se reinicia continuamente,
    # no se ancla a un nivel de ratio no estacionario)
    S = e.rolling(k).sum()

    mean_S = S.rolling(beta_window).mean()
    std_S = S.rolling(beta_window).std()

    z = (S - mean_S) / std_S
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "beta": beta,
            "e": e,
            "S": S,
            "mean_S": mean_S,
            "std_S": std_S,
            "z": z,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, beta_window, k, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_window, k, z_entry, z_exit, hold_max)
    z = ind["z"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo xagusd/corto xauusd), -1 = corto spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zt = z.iloc[i]
        if pd.isna(zt):
            continue
        t = idx[i]

        if position == 0:
            if zt < -z_entry:
                entradas_largo.loc[t] = True
                position = 1
                bars_in_pos = 0
            elif zt > z_entry:
                entradas_corto.loc[t] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zt) < z_exit or bars_in_pos >= hold_max:
                    salidas_largo.loc[t] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zt) < z_exit or bars_in_pos >= hold_max:
                    salidas_corto.loc[t] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto