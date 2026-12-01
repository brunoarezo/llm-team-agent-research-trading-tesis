import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_rapida": (5, 30, "int"),
    "ema_lenta": (20, 100, "int"),
    "vol_n": (5, 30, "int"),
    "contrac_mult": (0.3, 0.9, "float"),
    "chand_atr": (2.0, 6.0, "float"),
}


def indicators(df, ema_rapida, ema_lenta, vol_n, contrac_mult, chand_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=ema_rapida, adjust=False).mean()
    ema_slow = close.ewm(span=ema_lenta, adjust=False).mean()

    # Cruce alcista de EMAs (usa solo datos hasta la barra actual)
    cross_up = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    entry_raw = cross_up & (close > ema_fast) & (close > ema_slow)

    # Volatilidad realizada y su base de referencia (mediana móvil)
    returns = close.pct_change()
    realized_vol = returns.rolling(vol_n).std()
    vol_median = realized_vol.rolling(100).median()

    # ATR(14) causal
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Máximo alcanzado desde la última entrada (sin usar información futura):
    # se agrupa por el contador acumulado de entradas y se toma el máximo
    # corriente de "high" dentro de cada segmento.
    entry_group = entry_raw.cumsum()
    highest_high_since_entry = high.groupby(entry_group).cummax()

    chandelier_stop = highest_high_since_entry - chand_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["atr14"] = atr14
    out["highest_high_since_entry"] = highest_high_since_entry
    out["chandelier_stop"] = chandelier_stop
    out["entry_raw"] = entry_raw
    return out


def generate_signals(df, ema_rapida, ema_lenta, vol_n, contrac_mult, chand_atr):
    ind = indicators(df, ema_rapida, ema_lenta, vol_n, contrac_mult, chand_atr)
    close = df["close"]

    entries = ind["entry_raw"].fillna(False)

    vol_exhaustion = ind["realized_vol"] < (contrac_mult * ind["vol_median"])
    exit_ma = close < ind["ema_slow"]
    exit_chandelier = close < ind["chandelier_stop"]

    exits = (vol_exhaustion | exit_ma | exit_chandelier).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits