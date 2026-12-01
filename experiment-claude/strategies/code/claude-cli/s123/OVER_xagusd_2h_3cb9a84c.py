import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 23, "int"),
    "hold_bars": (3, 12, "int"),
    "n_ret": (2, 10, "int"),
    "umbral_ret": (-0.01, 0.03, "float"),
}


def _target_hour(hora_entrada):
    # Las barras son de 2h; se alinean a horas pares (0,2,4,...,22).
    # Se ancla hora_entrada a la hora par inferior, de forma puramente
    # determinista (no depende de los datos, solo del parametro).
    h = int(hora_entrada) % 24
    return (h // 2) * 2


def indicators(df, hora_entrada, hold_bars, n_ret, umbral_ret):
    close = df["close"]

    ret_n = close.pct_change(n_ret)

    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    target_hour = _target_hour(hora_entrada)
    target_hour_col = pd.Series(float(target_hour), index=df.index)

    hold_bars_col = pd.Series(float(hold_bars), index=df.index)

    margen_filtro = umbral_ret - ret_n

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "hour": hour,
            "target_hour": target_hour_col,
            "hold_bars": hold_bars_col,
            "margen_filtro": margen_filtro,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hold_bars, n_ret, umbral_ret):
    ind = indicators(df, hora_entrada, hold_bars, n_ret, umbral_ret)

    target_hour = _target_hour(hora_entrada)
    hour_match = df.index.hour == target_hour
    hour_match = pd.Series(hour_match, index=df.index)

    ret_ok = ind["ret_n"] < umbral_ret
    ret_ok = ret_ok.fillna(False)

    entries = (hour_match & ret_ok).fillna(False).astype(bool)

    exits = entries.shift(int(hold_bars), fill_value=False).astype(bool)

    return entries, exits