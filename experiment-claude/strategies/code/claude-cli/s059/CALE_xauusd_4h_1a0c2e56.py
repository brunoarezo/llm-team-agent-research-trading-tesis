import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 20, "int"),
    "filtro_ret": (-0.03, 0.08, "float"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_entrada, filtro_ret, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)   # Lunes=0 ... Viernes=4, Sabado=5, Domingo=6
    hour = pd.Series(idx.hour, index=idx)

    # Barra(s) del viernes con hora >= hora_entrada (candidatas a compra pre-cierre)
    is_friday = (dow == 4)
    hour_ok = (hour >= hora_entrada)
    friday_qualify = (is_friday & hour_ok).astype(float)

    # Cierre del viernes "cargado" en cada barra candidata, propagado hacia adelante
    # y retrasado una barra para obtener, en la propia barra candidata, el cierre
    # del viernes de la SEMANA ANTERIOR (sin usar informacion futura: solo shift(1)).
    friday_close_raw = df["close"].where(is_friday & hour_ok)
    prev_friday_close = friday_close_raw.ffill().shift(1)

    weekly_return = (df["close"] - prev_friday_close) / prev_friday_close

    # Barra de reapertura tras el cierre del viernes: primera barra de domingo o
    # lunes cuya barra ANTERIOR (shift(1), pasado) fue viernes.
    prev_dow = dow.shift(1)
    is_reopen = ((dow == 6) | (dow == 0)) & (prev_dow == 4)
    reopen_group = is_reopen.cumsum()

    # Numero de barra desde la ultima reapertura (0 = la propia barra de reapertura)
    bars_since_reopen = pd.Series(0, index=idx).groupby(reopen_group).cumcount()
    bars_since_reopen = bars_since_reopen.astype(float)

    out = pd.DataFrame(
        {
            "friday_qualify": friday_qualify,
            "weekly_return": weekly_return,
            "is_reopen": is_reopen.astype(float),
            "reopen_group": reopen_group.astype(float),
            "bars_since_reopen": bars_since_reopen,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, filtro_ret, hold_bars):
    ind = indicators(df, hora_entrada, filtro_ret, hold_bars)

    friday_qualify = ind["friday_qualify"] > 0.5
    return_filter = ind["weekly_return"] < filtro_ret  # NaN -> False (comparacion numpy)

    entries = (friday_qualify & return_filter).fillna(False)

    valid_group = ind["reopen_group"] > 0
    exits = ((ind["bars_since_reopen"] == float(hold_bars)) & valid_group).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits