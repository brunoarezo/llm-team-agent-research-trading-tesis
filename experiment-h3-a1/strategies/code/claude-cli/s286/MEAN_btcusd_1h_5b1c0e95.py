import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "caida_barras": (3, 20, "int"),
    "k": (1.0, 5.0, "float"),
    "expansion": (1.0, 3.0, "float"),
    "cierre_min": (0.4, 0.9, "float"),
}


def indicators(df, atr_n, caida_barras, k, expansion, cierre_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # La caída se mide con precios ANTERIORES a la barra actual (close previo
    # y close varias barras atrás), para no mezclar la métrica de desplome
    # con el cierre de la propia barra de absorción (que usamos aparte para
    # cierre_rel). Así no compiten dos condiciones sobre el mismo número.
    ref_close = close.shift(1 + caida_barras)
    caida = (prev_close - ref_close) / atr

    rango_barra = high - low
    rango_seguro = rango_barra.replace(0, np.nan)
    cierre_rel = (close - low) / rango_seguro

    out = pd.DataFrame(
        {
            "atr": atr,
            "caida": caida,
            "rango_barra": rango_barra,
            "cierre_rel": cierre_rel,
            "ref_close": ref_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, caida_barras, k, expansion, cierre_min):
    ind = indicators(df, atr_n, caida_barras, k, expansion, cierre_min)

    atr = ind["atr"].to_numpy()
    caida = ind["caida"].to_numpy()
    rango_barra = ind["rango_barra"].to_numpy()
    cierre_rel = ind["cierre_rel"].to_numpy()
    ref_close = ind["ref_close"].to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_max = 48  # barras máximas en la posición (2 días en 1h)
    stop_atr = 1.5  # múltiplos de ATR bajo el low de la barra de entrada

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    target_close = np.nan

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(caida[i])
                and not np.isnan(atr[i])
                and atr[i] > 0
                and not np.isnan(rango_barra[i])
                and not np.isnan(cierre_rel[i])
                and not np.isnan(ref_close[i])
                and caida[i] <= -k
                and rango_barra[i] >= expansion * atr[i]
                and cierre_rel[i] >= cierre_min
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_atr = atr[i]
                target_close = ref_close[i]
        else:
            hit_target = close[i] > target_close
            hit_stop = close[i] < (entry_low - stop_atr * entry_atr)
            hit_time = (i - entry_idx) >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                target_close = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s