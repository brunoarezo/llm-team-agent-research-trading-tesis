import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (2, 12, "int"),
    "hora_viernes": (0, 23, "int"),
    "hora_lunes": (0, 23, "int"),
    "k_atr": (1.0, 6.0, "float"),
    "hold_max": (24, 96, "int"),
}


def _atr(df, m=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=m, min_periods=m).mean()


def indicators(df, n_lookback, hora_viernes, hora_lunes, k_atr, hold_max):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    es_viernes_entrada = (dow == 4) & (hour == hora_viernes)
    es_lunes_salida = (dow == 0) & (hour == hora_lunes)

    retorno_lookback = df["close"].pct_change(n_lookback)

    atr_m = 14
    atr = _atr(df, m=atr_m)

    out = pd.DataFrame(index=idx)
    out["retorno_lookback"] = retorno_lookback
    out["atr"] = atr
    out["es_viernes_entrada"] = es_viernes_entrada.astype(int)
    out["es_lunes_salida"] = es_lunes_salida.astype(int)
    out["stop_dist"] = atr * k_atr
    return out


def generate_signals(df, n_lookback, hora_viernes, hora_lunes, k_atr, hold_max):
    ind = indicators(df, n_lookback, hora_viernes, hora_lunes, k_atr, hold_max)

    retorno_lookback = ind["retorno_lookback"]
    atr = ind["atr"]
    es_viernes_entrada = ind["es_viernes_entrada"].astype(bool)
    es_lunes_salida = ind["es_lunes_salida"].astype(bool)

    libro_vaciado = retorno_lookback < 0

    entries = es_viernes_entrada & libro_vaciado & atr.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    atr_vals = atr.values
    entries_idx = np.where(entries.values)[0]
    lunes_idx = np.where(es_lunes_salida.values)[0]

    for i in entries_idx:
        entry_price = close[i]
        stop_dist = atr_vals[i] * k_atr
        if np.isnan(stop_dist):
            continue
        stop_price = entry_price - stop_dist

        limite = min(i + hold_max, n - 1)

        candidatos_lunes = lunes_idx[(lunes_idx > i) & (lunes_idx <= limite)]
        salida_tiempo = candidatos_lunes[0] if len(candidatos_lunes) > 0 else limite

        salida_idx = salida_tiempo
        for j in range(i + 1, salida_tiempo + 1):
            if low[j] <= stop_price:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits