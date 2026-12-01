import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (10, 30, "int"),
    "atr_mult_entrada": (0.1, 1.0, "float"),
    "atr_mult_stop": (1.5, 5.0, "float"),
    "max_hold": (5, 40, "int"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()


def indicators(df, lookback_bars, atr_mult_entrada, atr_mult_stop, max_hold):
    close = df["close"]

    atr = _atr(df, 14)

    # Máximo de las lookback_bars barras previas, excluyendo la actual.
    prior_high = close.shift(1).rolling(window=lookback_bars, min_periods=lookback_bars).max()

    nivel_ruptura = prior_high + atr_mult_entrada * atr

    atr_mediana = atr.rolling(window=lookback_bars, min_periods=lookback_bars).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prior_high"] = prior_high
    out["nivel_ruptura"] = nivel_ruptura
    out["atr_mediana"] = atr_mediana
    out["close"] = close
    return out


def generate_signals(df, lookback_bars, atr_mult_entrada, atr_mult_stop, max_hold):
    close = df["close"]
    ind = indicators(df, lookback_bars, atr_mult_entrada, atr_mult_stop, max_hold)

    atr = ind["atr"]
    prior_high = ind["prior_high"]
    nivel_ruptura = ind["nivel_ruptura"]
    atr_mediana = ind["atr_mediana"]

    valid = prior_high.notna() & nivel_ruptura.notna() & atr.notna() & atr_mediana.notna()

    cruza_ruptura = close > nivel_ruptura
    filtro_vol = atr >= atr_mediana

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    nivel_entrada_actual = np.nan
    max_close_desde_entrada = np.nan

    n = len(df)
    close_vals = close.values
    cond_entrada_arr = (cruza_ruptura & filtro_vol & valid).values
    nivel_ruptura_arr = nivel_ruptura.values
    atr_arr = atr.values

    for i in range(n):
        if not en_posicion:
            if cond_entrada_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                nivel_entrada_actual = nivel_ruptura_arr[i]
                max_close_desde_entrada = close_vals[i]
        else:
            if close_vals[i] > max_close_desde_entrada:
                max_close_desde_entrada = close_vals[i]

            atr_actual = atr_arr[i]
            salida_trailing = (
                not np.isnan(atr_actual)
                and close_vals[i] <= max_close_desde_entrada - atr_mult_stop * atr_actual
            )
            salida_falso_quiebre = close_vals[i] < nivel_entrada_actual
            salida_tiempo = (i - barra_entrada) >= max_hold

            if salida_trailing or salida_falso_quiebre or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                nivel_entrada_actual = np.nan
                max_close_desde_entrada = np.nan

    return entries, exits