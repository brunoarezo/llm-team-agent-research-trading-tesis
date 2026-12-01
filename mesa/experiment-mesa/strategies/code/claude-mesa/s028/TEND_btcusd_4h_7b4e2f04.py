import pandas as pd
import numpy as np

PARAM_SPACE = {
    "r": (0.5, 3.0, "float"),
    "hold": (10, 30, "int"),
    "n_techo": (20, 60, "int"),
}


def indicators(df, r, hold, n_techo):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # H_N: techo del tramo sobre las N barras cerradas anteriores a la actual
    # (no incluye la barra actual -> shift(1) antes del rolling)
    h_n = high.shift(1).rolling(window=n_techo, min_periods=n_techo).max()

    # ATR20 clásico (true range sobre 20 barras), calculado con datos pasados
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    # umbral de retroceso y profundidad continua (en unidades de ATR)
    umbral_retroceso = h_n - r * atr20
    profundidad_atr = (h_n - close) / atr20

    # condicion de zona de retroceso (continua -> booleana)
    en_zona_retroceso = close <= umbral_retroceso

    # tendencia de 90 barras (alza)
    tendencia_90 = close - close.shift(90)

    out = pd.DataFrame(index=df.index)
    out["h_n"] = h_n
    out["atr20"] = atr20
    out["umbral_retroceso"] = umbral_retroceso
    out["profundidad_atr"] = profundidad_atr
    out["en_zona_retroceso"] = en_zona_retroceso
    out["tendencia_90"] = tendencia_90
    return out


def generate_signals(df, r, hold, n_techo):
    ind = indicators(df, r, hold, n_techo)
    close = df["close"]
    n = len(df)

    en_zona = ind["en_zona_retroceso"].fillna(False)
    # primer cruce hacia la zona de retroceso: hoy en zona, ayer no
    primer_cruce = en_zona & (~en_zona.shift(1).fillna(False))

    tendencia_alza = ind["tendencia_90"] > 0

    senal_decision = primer_cruce & tendencia_alza
    senal_decision = senal_decision.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr20 = ind["atr20"]
    h_n = ind["h_n"]

    in_position = False
    entry_idx = None
    entry_price = None
    h_n_frozen = None
    atr_at_entry = None
    bars_in_trade = 0

    i = 0
    while i < n:
        if not in_position:
            if senal_decision.iloc[i] and not pd.isna(atr20.iloc[i]) and not pd.isna(h_n.iloc[i]):
                # se entra en la apertura de la primera barra operable posterior a i (i+1),
                # salvo que esa barra sea la de 00:00, en cuyo caso se usa i+2.
                entry_candidate = i + 1
                if entry_candidate < n:
                    try:
                        hour = df.index[entry_candidate].hour
                    except AttributeError:
                        hour = None
                    if hour == 0:
                        entry_candidate = i + 2
                if entry_candidate < n:
                    entries.iloc[entry_candidate] = True
                    in_position = True
                    entry_idx = entry_candidate
                    entry_price = df["open"].iloc[entry_candidate]
                    h_n_frozen = h_n.iloc[i]
                    atr_at_entry = atr20.iloc[i]
                    bars_in_trade = 0
                    i = entry_candidate
        else:
            bars_in_trade += 1
            c = close.iloc[i]
            via_a = c >= h_n_frozen
            via_b = bars_in_trade >= hold
            via_c = c < (entry_price - 2.0 * atr_at_entry)

            if via_a or via_b or via_c:
                liq_idx = i
                try:
                    hour = df.index[liq_idx].hour
                except AttributeError:
                    hour = None
                if hour == 0 and liq_idx + 1 < n:
                    liq_idx = liq_idx + 1
                if liq_idx < n:
                    exits.iloc[liq_idx] = True
                in_position = False
                entry_idx = None
                entry_price = None
                h_n_frozen = None
                atr_at_entry = None
                bars_in_trade = 0
                i = liq_idx
        i += 1

    return entries, exits