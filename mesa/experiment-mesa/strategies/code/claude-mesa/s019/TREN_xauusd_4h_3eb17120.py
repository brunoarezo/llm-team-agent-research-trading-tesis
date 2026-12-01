import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "k_dose": (0.05, 0.40, "float"),
    "w_sigma": (60, 300, "int"),
    "target_mult": (0.5, 2.5, "float"),
    "hold_cycles": (1, 5, "int"),
}

_BARS_PER_DAY = 6  # barras de 4h por dia de broker: horas 0,4,8,12,16,20
_OPERABLE_HOURS = (4, 8, 12, 16, 20)


def indicators(df, k_dose, w_sigma, target_mult, hold_cycles):
    close = df["close"]
    hour = df.index.hour

    operable = pd.Series(np.isin(hour, _OPERABLE_HOURS), index=df.index)
    is_h12 = pd.Series(hour == 12, index=df.index)
    is_h16 = pd.Series(hour == 16, index=df.index)
    is_h20 = pd.Series(hour == 20, index=df.index)

    log_ret = np.log(close / close.shift(1))

    # sigma_bar: desviacion tipica de los retornos de las ultimas w_sigma
    # barras OPERABLES (horas 4,8,12,16,20), excluyendo la barra de hora 0 y
    # excluyendo tambien el retorno de la barra actual (solo informacion pasada).
    op_ret = log_ret[operable]
    sigma_op = op_ret.shift(1).rolling(w_sigma, min_periods=w_sigma).std()
    sigma_bar = sigma_op.reindex(df.index)

    # close del fixing AM (hora 12) alineado con la barra de hora 16 del mismo
    # dia de broker: en una serie de 4h sin huecos intradia, es la barra previa.
    close_h12_at_h16 = close.shift(1).where(is_h16)

    z = (close / close.shift(1) - 1) / sigma_bar
    z = z.where(is_h16)

    target_distance = target_mult * sigma_bar * math.sqrt(6 * hold_cycles)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma_bar"] = sigma_bar
    out["close_h12_at_h16"] = close_h12_at_h16
    out["z"] = z
    out["target_distance"] = target_distance
    out["is_h16"] = is_h16
    out["is_h20"] = is_h20
    out["operable"] = operable
    return out


def generate_signals(df, k_dose, w_sigma, target_mult, hold_cycles):
    ind = indicators(df, k_dose, w_sigma, target_mult, hold_cycles)

    hour = df.index.hour
    z = ind["z"]
    sigma_bar = ind["sigma_bar"]
    operable = ind["operable"].values
    high = df["high"].values
    open_ = df["open"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # senal en la barra de hora 16: dosis de fixing suficiente
    signal_h16 = (hour == 16) & (z.values >= k_dose) & (~np.isnan(z.values))

    hold_bars = hold_cycles * _BARS_PER_DAY  # tope derivado del mecanismo (<=120h)

    in_position = False
    entry_price = 0.0
    target_price = 0.0
    scheduled_exit_idx = -1

    for i in range(1, n):
        if in_position:
            h = hour[i]
            # objetivo anticipado: orden limitada en cualquier barra OPERABLE
            if operable[i] and high[i] >= target_price:
                exits.iloc[i] = True
                in_position = False
                continue
            # salida programada al cierre de la barra de hora 16 correspondiente
            if i >= scheduled_exit_idx and h == 16:
                exits.iloc[i] = True
                in_position = False
                continue
            # red de seguridad si un hueco de datos salta la barra de hora 16 exacta
            if i >= scheduled_exit_idx + _BARS_PER_DAY:
                exits.iloc[i] = True
                in_position = False
                continue
        else:
            if hour[i] == 20 and signal_h16[i - 1]:
                sigma = sigma_bar.iloc[i - 1]
                if not np.isnan(sigma) and sigma > 0:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = open_[i]
                    target_price = entry_price * (
                        1 + target_mult * sigma * math.sqrt(6 * hold_cycles)
                    )
                    # barra de hora 16 que origino la senal esta en i-1
                    scheduled_exit_idx = (i - 1) + hold_bars

    return entries, exits