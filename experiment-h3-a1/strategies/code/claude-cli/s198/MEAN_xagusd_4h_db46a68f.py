import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_close": (0.05, 0.45, "float"),   # posicion del cierre de capitulacion dentro de su rango (bajo = mas extremo)
    "range_mult": (1.0, 3.5, "float"),    # multiplo del ATR20 que debe superar el rango de la barra de capitulacion
    "hold_max": (3, 30, "int"),           # barras maximas en la operacion tras la entrada
    "stop_atr": (0.2, 2.5, "float"),      # multiplo del ATR20 restado al minimo de capitulacion para el stop
}


def indicators(df, pct_close, range_mult, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    rng = high - low
    close_pos = (close - low) / (high - low).replace(0, np.nan)
    vol_ma20 = volume.rolling(20, min_periods=20).mean()

    # barra de capitulacion: cierre en la parte baja de su rango, rango extremo
    # respecto al ATR y volumen de tics por encima de su media de 20 barras.
    cap_cond = (close_pos < pct_close) & (rng > range_mult * atr20) & (volume > vol_ma20)
    cap_cond = cap_cond.fillna(False)

    # ultimo maximo/minimo de una barra de capitulacion conocido hasta el momento
    # (solo propaga hacia adelante valores ya observados, sin usar datos futuros).
    cap_high = high.where(cap_cond).ffill()
    cap_low = low.where(cap_cond).ffill()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["close_pos"] = close_pos
    out["atr20"] = atr20
    out["vol_ma20"] = vol_ma20
    out["cap_cond"] = cap_cond.astype(float)
    out["cap_high"] = cap_high
    out["cap_low"] = cap_low
    return out


def generate_signals(df, pct_close, range_mult, hold_max, stop_atr):
    ind = indicators(df, pct_close, range_mult, hold_max, stop_atr)

    close = df["close"]
    rng = ind["range"]
    atr20 = ind["atr20"]
    cap_cond = ind["cap_cond"] > 0.5
    cap_high = ind["cap_high"]
    cap_low = ind["cap_low"]

    # confirmacion en la barra ya cerrada t: la barra anterior (t-1) fue de
    # capitulacion, el rango de t se ha contraido respecto al de t-1 y el
    # cierre de t es superior al de t-1 (la liquidacion se ha detenido).
    prev_cap = cap_cond.shift(1).fillna(False)
    range_contracted = rng < rng.shift(1)
    close_recovering = close > close.shift(1)

    entries = (prev_cap & range_contracted & close_recovering).fillna(False)

    # niveles de la barra de capitulacion que originan la entrada, vigentes
    # mientras dure la operacion (misma logica causal de ffill que en indicators).
    entry_num = entries.astype(int).cumsum()
    bars_since_entry = df.groupby(entry_num).cumcount()
    has_open_trade = entry_num > 0

    exit_target = close > cap_high
    exit_time = has_open_trade & (bars_since_entry >= hold_max)
    exit_stop = close < (cap_low - stop_atr * atr20)

    exits = ((exit_target | exit_time | exit_stop) & has_open_trade).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits