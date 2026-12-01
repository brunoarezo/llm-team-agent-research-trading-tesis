import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),   # hora (0-23) del viernes tarde americana para entrar
    "hora_salida": (2, 10, "int"),     # hora (0-23) del lunes europeo para salir
    "rango_mult": (0.5, 3.0, "float"), # filtro: rango de la barra de entrada <= rango_mult * ATR
    "atr_n": (5, 30, "int"),           # periodo del ATR
    "stop_atr": (1.0, 5.0, "float"),   # stop de pérdida flotante en múltiplos de ATR
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return tr, atr


def indicators(df, hora_entrada, hora_salida, rango_mult, atr_n, stop_atr):
    tr, atr = _atr(df, atr_n)
    bar_range = df["high"] - df["low"]
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    umbral_rango = rango_mult * atr

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "bar_range": bar_range,
            "umbral_rango": umbral_rango,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, rango_mult, atr_n, stop_atr):
    ind = indicators(df, hora_entrada, hora_salida, rango_mult, atr_n, stop_atr)

    dow = ind["dow"].to_numpy()
    hour = ind["hour"].to_numpy()
    atr = ind["atr"].to_numpy()
    bar_range = ind["bar_range"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Condición cruda de entrada: viernes (dow==4) a la hora objetivo, con
    # rango de barra por debajo del umbral (descarga ordenada de inventario,
    # no salida en cascada por noticia). Solo depende de datos hasta la
    # barra actual (ATR es una media móvil causal).
    raw_entry = (
        (dow == 4)
        & (hour == hora_entrada)
        & np.isfinite(atr)
        & (bar_range <= rango_mult * atr)
    )

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
        else:
            # Stop por pérdida flotante, medido con el ATR de la entrada.
            floating_loss = entry_price - close[i]
            stop_hit = np.isfinite(entry_atr) and floating_loss > stop_atr * entry_atr

            # Salida programada: primera barra del lunes a la hora objetivo.
            scheduled_exit = (dow[i] == 0) and (hour[i] == hora_salida)

            if stop_hit or scheduled_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits