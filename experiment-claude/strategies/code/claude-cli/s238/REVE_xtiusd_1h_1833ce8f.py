import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_look": (4, 16, "int"),
    "k_atr": (0.8, 3.0, "float"),
    "pct_vol": (0.55, 0.90, "float"),
    "pct_vol_regimen": (0.55, 0.90, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_look, k_atr, pct_vol, pct_vol_regimen, hold_max):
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
    atr = tr.rolling(24, min_periods=24).mean()

    # Retorno acumulado del tramo de caida (n_look barras), medido sobre
    # la barra actual, comparado con el ATR de la barra anterior al tramo
    ret_tramo = close / close.shift(n_look) - 1.0
    atr_prev_tramo = atr.shift(n_look)
    atr_rel_prev = atr_prev_tramo / close.shift(n_look)
    caida_umbral = -k_atr * atr_rel_prev
    en_caida = ret_tramo < caida_umbral

    # minimo del tramo (ventana de n_look+1 barras: la barra actual y las
    # n_look anteriores), solo con datos pasados/actuales
    min_tramo = low.rolling(n_look + 1, min_periods=n_look + 1).min()
    max_tramo = high.rolling(n_look + 1, min_periods=n_look + 1).max()

    # posicion (offset) dentro de la ventana donde ocurrio el minimo:
    # 0 = barra actual, n_look = la mas antigua de la ventana
    def _argmin_offset(arr):
        # arr viene de mas antigua (0) a mas reciente (-1) en la ventana
        return float(len(arr) - 1 - np.argmin(arr))

    offset_min = low.rolling(n_look + 1, min_periods=n_look + 1).apply(
        _argmin_offset, raw=True
    )

    # volumen umbral (percentil movil de las ultimas 200 barras, con datos
    # ya cerrados hasta la barra anterior para no usar la barra actual)
    vol_hist = volume.shift(1)
    vol_umbral = vol_hist.rolling(200, min_periods=200).quantile(pct_vol)

    # volumen de la barra que hizo el minimo del tramo: desplazamos volume
    # por el offset (numero de barras hacia atras desde la actual)
    vol_en_min = pd.Series(np.nan, index=df.index)
    offsets_validos = offset_min.dropna().astype(int)
    for idx_pos, off in zip(
        df.index.get_indexer(offsets_validos.index), offsets_validos.values
    ):
        if idx_pos - off >= 0:
            vol_en_min.iloc[idx_pos] = volume.iloc[idx_pos - off]

    climax = en_caida & (vol_en_min > vol_umbral)

    # ATR relativo actual y su percentil historico de 500 barras (regimen)
    atr_rel = atr / close
    atr_rel_hist = atr_rel.shift(1)
    atr_rel_pct = atr_rel_hist.rolling(500, min_periods=500).quantile(
        pct_vol_regimen
    )
    regimen_ok = atr_rel < atr_rel_pct

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_tramo"] = ret_tramo
    out["caida_umbral"] = caida_umbral
    out["en_caida"] = en_caida.astype(float)
    out["min_tramo"] = min_tramo
    out["max_tramo"] = max_tramo
    out["offset_min"] = offset_min
    out["vol_en_min"] = vol_en_min
    out["vol_umbral"] = vol_umbral
    out["climax"] = climax.astype(float)
    out["agotamiento"] = (
        climax & (low >= min_tramo) & (volume < vol_en_min)
    ).astype(float)
    out["atr_rel"] = atr_rel
    out["atr_rel_pct"] = atr_rel_pct
    out["regimen_ok"] = regimen_ok.astype(float)
    return out


def generate_signals(df, n_look, k_atr, pct_vol, pct_vol_regimen, hold_max):
    ind = indicators(
        df, n_look, k_atr, pct_vol, pct_vol_regimen, hold_max
    )
    close = df["close"]
    low = df["low"]

    disparo = (
        (ind["en_caida"] > 0)
        & (ind["climax"] > 0)
        & (low >= ind["min_tramo"])
        & (df["volume"] < ind["vol_en_min"])
        & (ind["regimen_ok"] > 0)
    )

    entries = disparo.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    min_tramo_entrada = np.nan
    max_tramo_entrada = np.nan
    atr_entrada = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    min_tramo_arr = ind["min_tramo"].to_numpy()
    max_tramo_arr = ind["max_tramo"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida = False

            if not np.isnan(max_tramo_entrada) and close_arr[i] > max_tramo_entrada:
                salida = True

            if not salida and not np.isnan(min_tramo_entrada) and not np.isnan(
                atr_entrada
            ):
                stop_level = min_tramo_entrada - 1.0 * atr_entrada
                if close_arr[i] < stop_level:
                    salida = True

            if not salida and barras_en_pos >= hold_max:
                salida = True

            if salida:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                min_tramo_entrada = np.nan
                max_tramo_entrada = np.nan
                atr_entrada = np.nan
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_pos = 0
                min_tramo_entrada = min_tramo_arr[i]
                max_tramo_entrada = max_tramo_arr[i]
                atr_entrada = atr_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits