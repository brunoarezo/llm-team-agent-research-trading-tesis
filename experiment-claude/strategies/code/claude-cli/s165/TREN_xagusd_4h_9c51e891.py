import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (100, 220, "int"),
    "n_lenta": (200, 400, "int"),
    "n_salida": (10, 60, "int"),
    "stop_atr": (1.5, 5.0, "float"),
    "vol_mult": (0.5, 1.5, "float"),
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_canal, n_lenta, n_salida, stop_atr, vol_mult):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Canal de Donchian: máximo de las n_canal barras ANTERIORES a t (sin incluir t).
    donchian_high = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()

    # Filtro de régimen: media móvil lenta sobre barras cerradas hasta t inclusive.
    sma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()

    # Media rápida de salida, sobre barras cerradas hasta t inclusive.
    sma_salida = close.rolling(window=n_salida, min_periods=n_salida).mean()

    # Filtro de participación: volumen medio de 50 barras (fijo, no es parámetro libre).
    vol_media50 = volume.rolling(window=50, min_periods=50).mean()
    vol_umbral = vol_mult * vol_media50

    # ATR(20) causal (fijo en 20 periodos; stop_atr es el multiplicador libre).
    tr = _true_range(df["high"], df["low"], close)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "sma_lenta": sma_lenta,
            "sma_salida": sma_salida,
            "vol_media50": vol_media50,
            "vol_umbral": vol_umbral,
            "atr20": atr20,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_canal, n_lenta, n_salida, stop_atr, vol_mult):
    ind = indicators(df, n_canal, n_lenta, n_salida, stop_atr, vol_mult)

    close = df["close"]
    volume = df["volume"]
    donchian_high = ind["donchian_high"]
    sma_lenta = ind["sma_lenta"]
    sma_salida = ind["sma_salida"]
    vol_umbral = ind["vol_umbral"]
    atr20 = ind["atr20"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_v = close.values
    volume_v = volume.values
    donchian_v = donchian_high.values
    sma_lenta_v = sma_lenta.values
    sma_salida_v = sma_salida.values
    vol_umbral_v = vol_umbral.values
    atr20_v = atr20.values

    for i in range(n):
        c = close_v[i]

        if in_position:
            cond_exit_ma = (not np.isnan(sma_salida_v[i])) and (c < sma_salida_v[i])
            cond_exit_stop = (not np.isnan(entry_atr)) and (
                c <= entry_price - stop_atr * entry_atr
            )
            if cond_exit_ma or cond_exit_stop:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if not in_position:
            if (
                not np.isnan(donchian_v[i])
                and not np.isnan(sma_lenta_v[i])
                and not np.isnan(vol_umbral_v[i])
                and not np.isnan(atr20_v[i])
            ):
                cond_break = c > donchian_v[i]
                cond_regime = c > sma_lenta_v[i]
                cond_vol = volume_v[i] >= vol_umbral_v[i]
                if cond_break and cond_regime and cond_vol:
                    entries.iat[i] = True
                    in_position = True
                    entry_price = c
                    entry_atr = atr20_v[i]

    return entries, exits