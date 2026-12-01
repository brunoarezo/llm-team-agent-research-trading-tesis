import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 300, "int"),
    "look_n": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "vol_q": (0.5, 0.95, "float"),
}


def indicators(df, ma_n, look_n, vol_n, vol_q):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Mínimo móvil de las últimas look_n barras (incluye la barra actual, sin futuro)
    roll_min = df["low"].rolling(look_n, min_periods=look_n).min()

    # Volatilidad realizada: desviación estándar de retornos logarítmicos
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Percentil expandido de la volatilidad realizada (solo pasado, sin lookahead)
    vol_percentile = realized_vol.expanding(min_periods=vol_n).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["roll_min"] = roll_min
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["above_ma"] = close > ma
    out["structure_intact"] = roll_min > ma
    out["calm"] = vol_percentile < vol_q
    return out


def generate_signals(df, ma_n, look_n, vol_n, vol_q):
    ind = indicators(df, ma_n, look_n, vol_n, vol_q)

    valid = ind["ma"].notna() & ind["roll_min"].notna() & ind["vol_percentile"].notna()

    entries = valid & ind["above_ma"] & ind["structure_intact"] & ind["calm"]

    close_below_ma = df["close"] < ind["ma"]
    vol_spike = ind["vol_percentile"] >= vol_q

    exits = valid & (close_below_ma | vol_spike)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits