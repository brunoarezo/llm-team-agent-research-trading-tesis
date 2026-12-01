import pandas as pd

PARAM_SPACE = {
    "donchian_n": (40, 200, "int"),
    "ma_lenta": (20, 120, "int"),
    "slope_n": (5, 40, "int"),
    "exit_n": (10, 80, "int"),
}


def indicators(df, donchian_n, ma_lenta, slope_n, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)
    canal_bajo_exit = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)
    media_lenta = close.rolling(window=ma_lenta, min_periods=ma_lenta).mean()
    media_lenta_ref = media_lenta.shift(slope_n)
    pendiente = media_lenta - media_lenta_ref

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_exit"] = canal_bajo_exit
    out["media_lenta"] = media_lenta
    out["media_lenta_ref"] = media_lenta_ref
    out["pendiente"] = pendiente
    return out


def generate_signals(df, donchian_n, ma_lenta, slope_n, exit_n):
    ind = indicators(df, donchian_n, ma_lenta, slope_n, exit_n)
    close = df["close"]

    ruptura_alcista = close > ind["canal_alto"]
    filtro_pendiente = ind["pendiente"] > 0

    entries = (ruptura_alcista & filtro_pendiente).fillna(False)
    exits = (close < ind["canal_bajo_exit"]).fillna(False)

    return entries, exits