import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dose": (1.0, 3.0, "float"),    # amplitud de la barra en múltiplos de la amplitud media operable
    "churn": (0.1, 0.5, "float"),   # |close-open|/(high-low): cuánto de la amplitud es desplazamiento neto
    "vent": (20, 200, "int"),       # nº de barras operables para la amplitud media
    "obj": (0.1, 3.0, "float"),     # objetivo de salida, en múltiplos de la amplitud de la barra de señal
    "hold": (2, 20, "int"),         # tenencia máxima en barras OPERABLES
}


def _operable_mask(df):
    # Barras cuya hora de reloj no es 00:00 (se excluyen de disparo, objetivo y cierre por tiempo)
    return pd.Series(df.index.hour != 0, index=df.index)


def indicators(df, dose, churn, vent, obj, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    operable = _operable_mask(df)

    rng = (high - low)
    amp = rng / close  # amplitud intra-barra relativa al close

    # cociente de desplazamiento neto sobre amplitud (churn ratio). NaN si high==low.
    churn_ratio = (close - open_).abs() / rng.replace(0.0, np.nan)

    # amp_media causal: media de 'amp' de las últimas 'vent' barras OPERABLES, excluyendo la actual.
    amp_op_only = amp.where(operable)          # NaN en barras no operables
    amp_op_seq = amp_op_only.dropna()          # solo observaciones de barras operables, en orden temporal
    min_p = max(5, vent // 4)
    amp_media_seq = amp_op_seq.rolling(window=vent, min_periods=min_p).mean().shift(1)
    amp_media = amp_media_seq.reindex(df.index)  # vuelve a la cuadrícula completa; NaN en no operables/insuficientes

    # objetivo hipotético de esa barra si fuese señal (valor continuo expuesto, sin usar datos futuros)
    hipotetico_target = close * (1.0 + obj * amp)

    out = pd.DataFrame(
        {
            "amp": amp,
            "churn_ratio": churn_ratio,
            "amp_media": amp_media,
            "operable": operable,
            "hipotetico_target": hipotetico_target,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dose, churn, vent, obj, hold):
    ind = indicators(df, dose, churn, vent, obj, hold)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    amp = ind["amp"].to_numpy()
    churn_ratio = ind["churn_ratio"].to_numpy()
    amp_media = ind["amp_media"].to_numpy()
    operable = ind["operable"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_price = np.nan
    bars_held = 0  # cuenta solo barras operables desde la entrada

    for i in range(n):
        if not operable[i]:
            # ni se evalúa objetivo ni cierre por tiempo, ni se dispara entrada
            continue

        if not in_position:
            if np.isnan(amp_media[i]):
                continue
            cond_amplitud = (high[i] > low[i]) and (amp[i] >= dose * amp_media[i])
            cond_desplazamiento = (not np.isnan(churn_ratio[i])) and (churn_ratio[i] <= churn)
            if cond_amplitud and cond_desplazamiento:
                entries[i] = True
                in_position = True
                target_price = close[i] * (1.0 + obj * amp[i])
                bars_held = 0
        else:
            bars_held += 1
            if close[i] >= target_price:
                exits[i] = True
                in_position = False
                target_price = np.nan
                bars_held = 0
            elif bars_held >= hold:
                exits[i] = True
                in_position = False
                target_price = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits