import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_hour": (14, 23, "int"),
    "drop_mult": (0.3, 2.5, "float"),
    "sd_len": (150, 1500, "int"),
    "hold_bars": (1, 16, "int"),
    "stop_sigma": (1.0, 4.0, "float"),
}

# Fracción de recuperación del retorno de la subasta a partir de la cual se
# considera que la concesión ya ha sido devuelta. No es un parámetro libre
# porque el contrato limita a 5 parámetros; se fija en un valor intermedio
# razonable (0.5) y no participa del barrido.
_RECOVER_FRAC = 0.5


def indicators(df, close_hour, drop_mult, sd_len, hold_bars, stop_sigma):
    close = df["close"]
    log_close = np.log(close)
    log_ret = log_close.diff()

    hours = df.index.hour
    is_close_bar = pd.Series(hours == close_hour, index=df.index)

    # sigma: desviación típica de los retornos log de 1h sobre las últimas
    # sd_len barras cerradas (no incluye la barra actual en el cómputo del
    # retorno, solo usa información pasada hasta t-1 inclusive para formar
    # la ventana que termina en t).
    sigma = log_ret.rolling(window=sd_len, min_periods=max(20, sd_len // 5)).std()

    # Retorno de la última hora de efectivo: close de la barra de cierre
    # menos close de la barra anterior (penúltima hora de efectivo).
    r = log_ret.where(is_close_bar)
    r_prev_close = log_close.shift(1)  # close de la penúltima hora de efectivo

    r_norm = r / sigma

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["is_close_bar"] = is_close_bar
    out["r_close_hour"] = r
    out["r_norm"] = r_norm
    out["r_prev_close_level"] = r_prev_close
    out["drop_mult"] = drop_mult
    out["stop_sigma"] = stop_sigma
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, close_hour, drop_mult, sd_len, hold_bars, stop_sigma):
    close = df["close"]
    ind = indicators(df, close_hour, drop_mult, sd_len, hold_bars, stop_sigma)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_close_bar = ind["is_close_bar"].values
    r_norm = ind["r_norm"].values
    r_close_hour = ind["r_close_hour"].values
    sigma = ind["sigma"].values
    close_vals = close.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_sigma = np.nan
    entry_r = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx

            # (b) el precio recupera recover_frac del retorno r medido desde
            # el cierre de la penúltima hora de efectivo.
            target_recovery = entry_price * math.exp(-_RECOVER_FRAC * entry_r)
            recovered = (not math.isnan(target_recovery)) and (
                close_vals[i] >= target_recovery
            )

            # (c) stop: el cierre cae por debajo del precio de entrada menos
            # stop_sigma * sigma (sigma medida en la entrada).
            stopped = (not math.isnan(entry_sigma)) and (
                close_vals[i] <= entry_price * math.exp(-stop_sigma * entry_sigma)
            )

            # (a) han transcurrido hold_bars barras desde la entrada.
            time_out = bars_held >= hold_bars

            if recovered or stopped or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_sigma = np.nan
                entry_r = np.nan
            continue

        # Solo se puede entrar en la barra de cierre de efectivo, una vez al
        # día, sin posición abierta.
        if not in_position and is_close_bar[i]:
            rn = r_norm[i]
            rr = r_close_hour[i]
            sg = sigma[i]
            if (
                not math.isnan(rn)
                and not math.isnan(rr)
                and not math.isnan(sg)
                and rn <= -drop_mult
            ):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_sigma = sg
                entry_r = rr

    return entries, exits