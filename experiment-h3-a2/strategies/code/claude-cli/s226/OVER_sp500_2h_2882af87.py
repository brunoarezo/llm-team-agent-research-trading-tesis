import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tics": (20, 80, "int"),
    "pct_tics_bajo": (10.0, 40.0, "float"),
    "max_ext_atr": (0.5, 3.0, "float"),
    "hold_bars": (1, 4, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_tics, pct_tics_bajo, max_ext_atr, hold_bars, stop_atr):
    volumen = df["volume"]
    close = df["close"]

    # Volumen mínimo relativo dentro de la ventana de n_tics barras: proxy
    # del tramo de menor liquidez (nocturno) usando solo datos ya cerrados.
    percentil_vol = volumen.rolling(n_tics, min_periods=n_tics).quantile(
        pct_tics_bajo / 100.0
    )
    volumen_bajo = volumen <= percentil_vol

    media_close = close.rolling(n_tics, min_periods=n_tics).mean()
    atr = _atr(df, n_tics)

    extension_atr = (close - media_close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["volumen"] = volumen
    out["percentil_vol"] = percentil_vol
    out["volumen_bajo"] = volumen_bajo.astype(float)
    out["media_close"] = media_close
    out["atr"] = atr
    out["extension_atr"] = extension_atr
    return out


def generate_signals(df, n_tics, pct_tics_bajo, max_ext_atr, hold_bars, stop_atr):
    ind = indicators(df, n_tics, pct_tics_bajo, max_ext_atr, hold_bars, stop_atr)

    entradas_raw = ind["volumen_bajo"].astype(bool) & (
        ind["extension_atr"] <= max_ext_atr
    )
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = np.nan

    close = df["close"].values
    entradas_raw_vals = entradas_raw.values
    atr_vals = ind["atr"].values

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
                precio_entrada = close[i]
        else:
            barras_en_pos += 1
            atr_i = atr_vals[i]
            stop_hit = False
            if not np.isnan(atr_i) and atr_i > 0:
                if close[i] <= precio_entrada - stop_atr * atr_i:
                    stop_hit = True

            if barras_en_pos >= hold_bars or stop_hit:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = np.nan

    return entradas, salidas