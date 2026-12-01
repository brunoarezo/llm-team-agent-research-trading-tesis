import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_div": (2, 10, "int"),
    "d_div": (0.008, 0.03, "float"),
    "a_max": (0.1, 1.3, "float"),
    "hold_max": (2, 6, "int"),
    "conv_frac": (0.2, 0.8, "float"),
}


def indicators(df_a, df_b, w_div, d_div, a_max, hold_max, conv_frac):
    """
    df_a = MSFT, df_b = AMZN.
    Divergencia de retornos logaritmicos de w_div barras (D = dA - dB) y
    simetria de la actividad de volumen de cada pata frente a su propia
    mediana de 120 barras previas. Todo calculado con barras ya cerradas,
    sin ningun agregado de la sesion en curso.
    """
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    # Retorno logaritmico de las ultimas w_div barras cerradas (incluye la barra actual,
    # que ya esta cerrada en el instante de decision; no usa nada posterior).
    dA = np.log(close_a / close_a.shift(w_div))
    dB = np.log(close_b / close_b.shift(w_div))
    D = dA - dB

    # Mediana de volumen de las 120 barras PREVIAS (excluye la barra actual).
    med_a = vol_a.shift(1).rolling(120).median()
    med_b = vol_b.shift(1).rolling(120).median()
    act_A = np.log(vol_a / med_a)
    act_B = np.log(vol_b / med_b)
    asimetria = (act_A - act_B).abs()

    hour = pd.Series(df_a.index.hour, index=df_a.index)

    out = pd.DataFrame(
        {
            "dA": dA,
            "dB": dB,
            "D": D,
            "act_A": act_A,
            "act_B": act_B,
            "asimetria": asimetria,
            "hour": hour,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, w_div, d_div, a_max, hold_max, conv_frac):
    ind = indicators(df_a, df_b, w_div, d_div, a_max, hold_max, conv_frac)

    idx = df_a.index
    n = len(idx)

    entry_long = pd.Series(False, index=idx)
    exit_long = pd.Series(False, index=idx)
    entry_short = pd.Series(False, index=idx)
    exit_short = pd.Series(False, index=idx)

    D = ind["D"].to_numpy()
    asim = ind["asimetria"].to_numpy()
    actA = ind["act_A"].to_numpy()
    actB = ind["act_B"].to_numpy()
    hour = ind["hour"].to_numpy()
    date_vals = idx.date  # fecha de sesion de cada barra (metadato de calendario, no precio futuro)

    entry_hours = (17, 18, 19)

    position = 0  # 0 = plano, 1 = largo el spread (comprar MSFT / vender AMZN), -1 = corto el spread
    entry_i = -1
    entry_sign = 0
    entry_date = None

    for i in range(n):
        exited_this_bar = False

        if position != 0:
            exit_now = False

            # (a) convergencia: |D| ha caido por debajo de (1-conv_frac)*d_div, conservando el signo original
            if not np.isnan(D[i]):
                conv_level = (1.0 - conv_frac) * d_div
                if entry_sign == 1:
                    # se entro con D <= -d_div (negativo); converge cuando sube por encima de -conv_level
                    if D[i] >= -conv_level:
                        exit_now = True
                else:
                    # se entro con D >= +d_div (positivo); converge cuando baja por debajo de +conv_level
                    if D[i] <= conv_level:
                        exit_now = True

            # (b) tope de tenencia en barras
            if (i - entry_i) >= hold_max:
                exit_now = True

            # (c) cierre obligatorio en la ultima barra operable de la sesion de entrada
            #     (hora de broker 22) o si la sesion cambia en la siguiente barra disponible
            is_last_bar_of_session = (i == n - 1) or (date_vals[i + 1] != entry_date)
            if date_vals[i] != entry_date:
                exit_now = True
            elif hour[i] == 22 or is_last_bar_of_session:
                exit_now = True

            if exit_now:
                if entry_sign == 1:
                    exit_long.iloc[i] = True
                else:
                    exit_short.iloc[i] = True
                position = 0
                entry_i = -1
                entry_sign = 0
                entry_date = None
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            if (
                hour[i] in entry_hours
                and not np.isnan(D[i])
                and not np.isnan(asim[i])
                and not np.isnan(actA[i])
                and not np.isnan(actB[i])
            ):
                activas = actA[i] > 0 and actB[i] > 0
                if D[i] <= -d_div and asim[i] <= a_max and activas:
                    entry_long.iloc[i] = True
                    position = 1
                    entry_i = i
                    entry_sign = 1
                    entry_date = date_vals[i]
                elif D[i] >= d_div and asim[i] <= a_max and activas:
                    entry_short.iloc[i] = True
                    position = -1
                    entry_i = i
                    entry_sign = -1
                    entry_date = date_vals[i]

    return entry_long, exit_long, entry_short, exit_short