import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "caida_mult": (0.5, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "espera_max": (1, 8, "int"),
    "ma_corta": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, caida_mult, vol_mult, espera_max, ma_corta):
    atr = _atr(df, atr_n)
    bar_ret = (df["close"] - df["open"]) / df["open"]
    umbral_caida = -caida_mult * atr / df["close"]

    vol_mediana = df["volume"].shift(1).rolling(atr_n, min_periods=atr_n).median()
    umbral_vol = vol_mult * vol_mediana

    cascada = (bar_ret < umbral_caida) & (df["volume"] > umbral_vol)

    sma_corta = df["close"].rolling(ma_corta, min_periods=ma_corta).mean()
    barra_estabiliza = df["close"] >= df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_ret"] = bar_ret
    out["umbral_caida"] = umbral_caida
    out["vol_mediana"] = vol_mediana
    out["umbral_vol"] = umbral_vol
    out["cascada"] = cascada.astype(float)
    out["sma_corta"] = sma_corta
    out["barra_estabiliza"] = barra_estabiliza.astype(float)
    return out


def generate_signals(df, atr_n, caida_mult, vol_mult, espera_max, ma_corta):
    ind = indicators(df, atr_n, caida_mult, vol_mult, espera_max, ma_corta)
    n = len(df)

    cascada = ind["cascada"].to_numpy().astype(bool)
    estabiliza = ind["barra_estabiliza"].to_numpy().astype(bool)
    close = df["close"].to_numpy()
    sma_corta = ind["sma_corta"].to_numpy()

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    hold_max = espera_max * 4  # limite de barras en posicion, derivado del propio parametro de espera

    i = 0
    en_posicion = False
    entry_idx = -1

    while i < n:
        if not en_posicion:
            if cascada[i]:
                # buscar la primera barra que estabiliza dentro de espera_max barras siguientes
                limite = min(i + espera_max, n - 1)
                j = i + 1
                entrada_encontrada = -1
                while j <= limite:
                    if estabiliza[j]:
                        entrada_encontrada = j
                        break
                    j += 1
                if entrada_encontrada != -1:
                    entradas[entrada_encontrada] = True
                    en_posicion = True
                    entry_idx = entrada_encontrada
                    i = entrada_encontrada
                else:
                    i = limite
            i += 1
        else:
            barras_en_posicion = i - entry_idx
            if not np.isnan(sma_corta[i]) and close[i] > sma_corta[i]:
                salidas[i] = True
                en_posicion = False
                entry_idx = -1
            elif barras_en_posicion >= hold_max:
                salidas[i] = True
                en_posicion = False
                entry_idx = -1
            i += 1

    entradas_s = pd.Series(entradas, index=df.index)
    salidas_s = pd.Series(salidas, index=df.index)
    return entradas_s, salidas_s