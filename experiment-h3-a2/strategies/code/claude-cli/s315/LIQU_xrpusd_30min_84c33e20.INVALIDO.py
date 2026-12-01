import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (1.0, 4.0, "float"),        # multiplo de ATR para definir caida extrema
    "atr_n": (5, 30, "int"),         # periodo del ATR
    "q_vol": (1.2, 4.0, "float"),    # multiplo de mediana de volumen para la barra de cascada
    "r_vol": (0.3, 1.0, "float"),    # multiplo de mediana de volumen para la barra de colapso
    "hold_max": (5, 60, "int"),      # barras maximas en posicion
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k, atr_n, q_vol, r_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR "de barras anteriores": no incluye la barra actual
    atr_prev = atr.shift(1)

    # caida de la barra actual, en unidades de precio (no de retorno)
    drop = close.diff()

    # mediana de volumen de las ultimas 96 barras, causal (no incluye la barra actual)
    vol_median96 = volume.shift(1).rolling(96, min_periods=48).median()

    # barra de cascada: caida extrema + volumen explosivo
    cascade_price_cond = drop < (-k * atr_prev)
    cascade_vol_cond = volume > (q_vol * vol_median96)
    cascade = (cascade_price_cond & cascade_vol_cond).fillna(False)

    # barra de colapso de actividad: volumen por debajo de la mediana
    collapse_vol_cond = (volume < (r_vol * vol_median96)).fillna(False)

    # la entrada se evalua en la barra siguiente a la cascada, ya cerrada
    entry_signal = (cascade.shift(1).fillna(False)) & collapse_vol_cond

    # cierre previo al desplome: cierre de la barra anterior a la barra de cascada
    pre_drop_close = close.shift(2)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["drop"] = drop
    out["vol_median96"] = vol_median96
    out["cascade_price_cond"] = cascade_price_cond.astype(float)
    out["cascade_vol_cond"] = cascade_vol_cond.astype(float)
    out["cascade"] = cascade.astype(float)
    out["collapse_vol_cond"] = collapse_vol_cond.astype(float)
    out["entry_signal"] = entry_signal.astype(float)
    out["pre_drop_close"] = pre_drop_close

    return out


def generate_signals(df, k, atr_n, q_vol, r_vol, hold_max):
    ind = indicators(df, k, atr_n, q_vol, r_vol, hold_max)

    close = df["close"]
    entry_raw = ind["entry_signal"].fillna(0).astype(bool)
    pre_drop_close = ind["pre_drop_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    threshold = np.nan

    close_vals = close.values
    entry_raw_vals = entry_raw.values
    pre_drop_vals = pre_drop_close.values

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                thr = pre_drop_vals[i]
                if not np.isnan(thr):
                    in_position = True
                    entry_idx = i
                    threshold = thr
                    entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            if close_vals[i] >= threshold or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits