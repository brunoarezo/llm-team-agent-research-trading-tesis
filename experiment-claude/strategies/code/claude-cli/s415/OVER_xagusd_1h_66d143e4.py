import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_al_cierre": (1, 6, "int"),
    "ratio_rango": (0.3, 1.3, "float"),
    "ratio_act": (0.4, 1.4, "float"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, barras_al_cierre, ratio_rango, ratio_act, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr20 = tr.rolling(20, min_periods=20).mean()
    rango_ratio = tr / atr20

    vol_media20 = volume.rolling(20, min_periods=20).mean()
    act_ratio = volume / vol_media20

    ret_3b = close.pct_change(3)

    hora = df.index.hour
    hora_serie = pd.Series(hora, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr20"] = atr20
    out["rango_ratio"] = rango_ratio
    out["vol_media20"] = vol_media20
    out["act_ratio"] = act_ratio
    out["ret_3b"] = ret_3b
    out["hora"] = hora_serie
    return out


def generate_signals(df, barras_al_cierre, ratio_rango, ratio_act, hold_bars):
    ind = indicators(df, barras_al_cierre, ratio_rango, ratio_act, hold_bars)

    hora = ind["hora"]
    # Ventana de sesión americana: 13:00-22:00 UTC aprox (NYSE+futuros metales).
    americana_inicio = 13
    americana_fin = 22

    es_americana = (hora >= americana_inicio) & (hora < americana_fin)
    es_americana_sig = es_americana.shift(-1).fillna(False).infer_objects(copy=False)
    # Barra número `barras_al_cierre` antes del cierre: la siguiente barra ya
    # no es americana, o quedan exactamente (barras_al_cierre - 1) barras
    # americanas restantes contando desde la actual (sin mirar al futuro:
    # usamos la hora de la barra actual para calcular cuántas horas faltan
    # hasta `americana_fin` dentro de la misma sesión).
    horas_restantes = americana_fin - hora
    es_cierre_objetivo = es_americana & (horas_restantes == barras_al_cierre)

    cond_rango = ind["rango_ratio"] < ratio_rango
    cond_act = ind["act_ratio"] < ratio_act
    cond_momentum = ind["ret_3b"] <= 0

    cond_rango = cond_rango.fillna(False)
    cond_act = cond_act.fillna(False)
    cond_momentum = cond_momentum.fillna(False)

    entries = es_cierre_objetivo & cond_rango & cond_act & cond_momentum
    entries = entries.fillna(False)

    exits = entries.shift(hold_bars).fillna(False).infer_objects(copy=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits