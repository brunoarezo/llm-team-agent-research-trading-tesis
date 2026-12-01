import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_ventana": (5, 20, "int"),
    "gap_umbral": (0.0, 0.015, "float"),
    "ma_ventana": (20, 80, "int"),
    "max_barras": (20, 80, "int"),
}


def _overnight_gap(df):
    # Detecta el primer barra de cada dia de sesion (cambio de fecha)
    dates = df.index.normalize()
    is_first_bar = dates != dates.to_series().shift(1).values

    # close de la ultima barra del dia anterior, propagado hacia adelante
    prev_day_last_close = pd.Series(np.where(is_first_bar, df["close"].shift(1), np.nan),
                                     index=df.index).ffill()

    gap = pd.Series(0.0, index=df.index)
    valid = is_first_bar & prev_day_last_close.notna() & (df["open"] > 0) & (prev_day_last_close > 0)
    gap.loc[valid] = np.log(df["open"][valid] / prev_day_last_close[valid])
    return gap


def indicators(df, gap_ventana, gap_umbral, ma_ventana, max_barras):
    gap = _overnight_gap(df)
    gap_suma = gap.rolling(window=gap_ventana, min_periods=gap_ventana).sum()
    ma = df["close"].rolling(window=ma_ventana, min_periods=ma_ventana).mean()

    out = pd.DataFrame(index=df.index)
    out["overnight_gap"] = gap
    out["gap_suma"] = gap_suma
    out["ma"] = ma
    out["close_sobre_ma"] = df["close"] - ma
    return out


def generate_signals(df, gap_ventana, gap_umbral, ma_ventana, max_barras):
    ind = indicators(df, gap_ventana, gap_umbral, ma_ventana, max_barras)
    gap_suma = ind["gap_suma"]
    ma = ind["ma"]
    close = df["close"]

    cond_momentum = gap_suma > gap_umbral
    cond_tendencia = close > ma
    entry_cond = (cond_momentum & cond_tendencia).fillna(False)

    exit_cond_signal = (~(gap_suma > 0).fillna(False)) | (~(close > ma).fillna(False))

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entry_vals = entry_cond.values
    exit_vals = exit_cond_signal.values
    valid_vals = (gap_suma.notna() & ma.notna()).values

    for i in range(len(df)):
        if not en_posicion:
            if valid_vals[i] and entry_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if (valid_vals[i] and exit_vals[i]) or barras_en_posicion >= max_barras:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits