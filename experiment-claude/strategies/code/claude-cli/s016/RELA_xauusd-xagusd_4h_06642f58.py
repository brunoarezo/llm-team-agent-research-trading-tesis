import pandas as pd
import numpy as np

# Contrato de PAR: df_a = xauusd, df_b = xagusd
# Spread s = log(close_a) - log(close_b) = log(xau) - log(xag)
# "Largo el spread"  = comprar xauusd (A) y vender xagusd (B)  -> se activa cuando s está
#                       ANORMALMENTE BAJO frente a su ancla de largo plazo (plata cara / oro barato en log-ratio)
# "Corto el spread"  = comprar xagusd (B) y vender xauusd (A)  -> se activa cuando s está
#                       ANORMALMENTE ALTO frente a su ancla (plata liquidada / oro caro en log-ratio)

PARAM_SPACE = {
    "L": (300, 1500, "int"),          # ventana larga (barras 4h) para la media y desviación ancla
    "k": (1.0, 4.0, "float"),         # múltiplo de sd para definir dislocación aguda
    "w": (3, 30, "int"),              # nº de barras recientes en las que debió estar "dentro" de la banda
    "H": (20, 150, "int"),            # nº máximo de barras en posición (salida por tiempo)
    "stop_mult": (1.5, 4.0, "float"), # múltiplo adicional de k*sd para el stop de ruptura de régimen
}


def indicators(df_a, df_b, L, k, w, H, stop_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    mu = s.rolling(window=L, min_periods=L).mean()
    sd = s.rolling(window=L, min_periods=L).std(ddof=0)

    upper = mu + k * sd
    lower = mu - k * sd
    upper_stop = mu + stop_mult * k * sd
    lower_stop = mu - stop_mult * k * sd

    inside = ((s > lower) & (s < upper)).astype(float)
    # "dentro de la banda" en alguna de las w barras previas (sin incluir la actual) -> aceleración
    recently_inside = inside.shift(1).rolling(window=w, min_periods=1).max()
    recently_inside = recently_inside.fillna(0.0).astype(bool)

    sd_safe = sd.replace(0.0, np.nan)
    z = (s - mu) / sd_safe

    out = pd.DataFrame(
        {
            "s": s,
            "mu": mu,
            "sd": sd,
            "z": z,
            "upper": upper,
            "lower": lower,
            "upper_stop": upper_stop,
            "lower_stop": lower_stop,
            "recently_inside": recently_inside,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, L, k, w, H, stop_mult):
    ind = indicators(df_a, df_b, L, k, w, H, stop_mult)

    s = ind["s"]
    mu = ind["mu"]
    upper = ind["upper"]
    lower = ind["lower"]
    upper_stop = ind["upper_stop"]
    lower_stop = ind["lower_stop"]
    recently_inside = ind["recently_inside"]

    valid = mu.notna() & ind["sd"].notna() & (ind["sd"] > 0)

    # s bajo -> spread "caro" comprar A / vender B -> LARGO el spread
    raw_long = (s < lower) & recently_inside & valid
    # s alto -> spread "barato" comprar B / vender A -> CORTO el spread
    raw_short = (s > upper) & recently_inside & valid
    raw_short = raw_short & ~raw_long  # exclusividad de guarda (lower<upper ya lo garantiza)

    idx = s.index
    n = len(idx)

    s_v = s.to_numpy()
    mu_v = mu.to_numpy()
    lower_stop_v = lower_stop.to_numpy()
    upper_stop_v = upper_stop.to_numpy()
    raw_long_v = raw_long.to_numpy()
    raw_short_v = raw_short.to_numpy()
    valid_v = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    xc = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_i = -1

    for i in range(n):
        if not valid_v[i]:
            continue

        if position == 0:
            if raw_long_v[i]:
                el[i] = True
                position = 1
                entry_i = i
            elif raw_short_v[i]:
                ec[i] = True
                position = -1
                entry_i = i

        elif position == 1:
            held = i - entry_i
            reverted = s_v[i] >= mu_v[i]
            timed_out = held >= H
            regime_break = s_v[i] <= lower_stop_v[i]
            if reverted or timed_out or regime_break:
                xl[i] = True
                position = 0
                entry_i = -1

        elif position == -1:
            held = i - entry_i
            reverted = s_v[i] <= mu_v[i]
            timed_out = held >= H
            regime_break = s_v[i] >= upper_stop_v[i]
            if reverted or timed_out or regime_break:
                xc[i] = True
                position = 0
                entry_i = -1

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(xl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(xc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto