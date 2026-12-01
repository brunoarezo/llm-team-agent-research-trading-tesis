import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (2, 20, "int"),
    "k": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, w, k):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retornos log de una barra (para estimar media/desviacion del spread)
    ret_a_1 = np.log(close_a / close_a.shift(1))
    ret_b_1 = np.log(close_b / close_b.shift(1))
    diff_1 = ret_a_1 - ret_b_1

    # Media y desviacion del diferencial de 1 barra, estimadas SOLO con las
    # 500 barras previas (shift(1) evita usar la barra actual)
    mu = diff_1.shift(1).rolling(500).mean()
    s = diff_1.shift(1).rolling(500).std()

    # Retornos log de la ventana w en cada pata
    r_a_w = np.log(close_a / close_a.shift(w))
    r_b_w = np.log(close_b / close_b.shift(w))

    # Divergencia centrada por la media esperada en w barras
    d = (r_a_w - r_b_w) - w * mu

    # Umbral de entrada/salida escalado por la volatilidad de w barras
    threshold = k * s * np.sqrt(w)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_1"] = ret_a_1
    out["ret_b_1"] = ret_b_1
    out["diff_1"] = diff_1
    out["mu"] = mu
    out["s"] = s
    out["r_a_w"] = r_a_w
    out["r_b_w"] = r_b_w
    out["d"] = d
    out["threshold"] = threshold
    return out


def generate_signals(df_a, df_b, w, k):
    ind = indicators(df_a, df_b, w, k)

    idx = df_a.index
    n = len(idx)

    d = ind["d"].values
    threshold = ind["threshold"].values
    r_a_w = ind["r_a_w"].values
    r_b_w = ind["r_b_w"].values
    hours = idx.hour

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    REVERT_FRAC = 0.35
    BLOWOUT_MULT = 2.0
    SESSION_CLOSE_HOUR = 22

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    entry_d = 0.0

    for i in range(n):
        hour_i = hours[i]
        d_i = d[i]
        th_i = threshold[i]

        if pos == 0:
            if hour_i == SESSION_CLOSE_HOUR:
                continue  # no se abre posicion en la ultima barra de la sesion

            if (
                not math.isnan(d_i)
                and not math.isnan(th_i)
                and not math.isnan(r_a_w[i])
                and not math.isnan(r_b_w[i])
            ):
                both_fell = (r_a_w[i] < 0.0) and (r_b_w[i] < 0.0)
                if both_fell:
                    if d_i < -th_i:
                        entries_long[i] = True
                        pos = 1
                        entry_d = d_i
                    elif d_i > th_i:
                        entries_short[i] = True
                        pos = -1
                        entry_d = d_i
        else:
            force_close = hour_i == SESSION_CLOSE_HOUR
            reverted = False
            blown_out = False

            if not math.isnan(d_i):
                if pos == 1:
                    # entry_d < 0 ; target de reversion mas cercano a cero
                    target = REVERT_FRAC * entry_d
                    blowout = BLOWOUT_MULT * entry_d
                    reverted = d_i >= target
                    blown_out = d_i <= blowout
                else:
                    # entry_d > 0
                    target = REVERT_FRAC * entry_d
                    blowout = BLOWOUT_MULT * entry_d
                    reverted = d_i <= target
                    blown_out = d_i >= blowout

            if reverted or blown_out or force_close:
                if pos == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                pos = 0
                entry_d = 0.0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto