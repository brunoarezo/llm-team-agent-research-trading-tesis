import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian": (10, 60, "int"),
    "ventana_espera": (3, 30, "int"),
    "tol_atr": (0.05, 1.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
    "hold_max": (10, 150, "int"),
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


def indicators(df, donchian, ventana_espera, tol_atr, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = high.shift(1).rolling(donchian, min_periods=donchian).max()
    donchian_mean = close.shift(1).rolling(donchian, min_periods=donchian).mean()
    atr = _atr(df, donchian)

    # Ruptura confirmada en la barra actual: close supera el máximo Donchian previo
    ruptura_actual = close > donchian_high

    # ¿Hubo una ruptura en alguna de las últimas `ventana_espera` barras
    # (incluyendo la actual), usando solo información ya conocida en cada barra?
    ruptura_reciente = (
        ruptura_actual.rolling(ventana_espera, min_periods=1).max().astype(bool)
    )

    # Nivel de ruptura: el máximo Donchian vigente en la barra donde ocurrió
    # la ruptura más reciente dentro de la ventana. Se construye propagando
    # hacia adelante (ffill) el donchian_high observado el instante en que
    # ruptura_actual fue True, sin mirar al futuro.
    nivel_ruptura_raw = donchian_high.where(ruptura_actual)
    nivel_ruptura = nivel_ruptura_raw.ffill()

    # Edad (en barras) desde la última ruptura confirmada, para poder exigir
    # que la ruptura haya ocurrido dentro de `ventana_espera` barras.
    idx_ruptura = pd.Series(np.where(ruptura_actual, np.arange(len(df)), np.nan), index=df.index)
    idx_ruptura_ffill = idx_ruptura.ffill()
    barras_desde_ruptura = pd.Series(np.arange(len(df)), index=df.index) - idx_ruptura_ffill

    distancia_a_nivel = (low - nivel_ruptura) / atr

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_mean": donchian_mean,
            "atr": atr,
            "ruptura_actual": ruptura_actual.astype(float),
            "ruptura_reciente": ruptura_reciente.astype(float),
            "nivel_ruptura": nivel_ruptura,
            "barras_desde_ruptura": barras_desde_ruptura,
            "distancia_a_nivel_atr": distancia_a_nivel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian, ventana_espera, tol_atr, stop_atr, hold_max):
    ind = indicators(df, donchian, ventana_espera, tol_atr, stop_atr, hold_max)

    close = df["close"]
    low = df["low"]

    nivel_ruptura = ind["nivel_ruptura"]
    donchian_mean = ind["donchian_mean"]
    atr = ind["atr"]
    barras_desde_ruptura = ind["barras_desde_ruptura"]

    valid = nivel_ruptura.notna() & donchian_mean.notna() & atr.notna()

    ruptura_dentro_ventana = valid & (barras_desde_ruptura <= ventana_espera) & (barras_desde_ruptura >= 0)

    # Estructura intacta: precio aún por encima de la media Donchian
    estructura_intacta = close > donchian_mean

    # Retroceso: el low toca el nivel de ruptura o hasta tol_atr*ATR por encima
    toque_nivel = (low <= nivel_ruptura + tol_atr * atr) & (low >= nivel_ruptura - tol_atr * atr)

    # Rechazo: el close vuelve a quedar por encima del nivel de ruptura
    rechazo = close > nivel_ruptura

    entries = (
        ruptura_dentro_ventana
        & estructura_intacta
        & toque_nivel
        & rechazo
    ).fillna(False)

    # --- Salidas ---
    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy(dtype=float)
    donchian_mean_arr = donchian_mean.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    max_price = -np.inf

    for i in range(n):
        if in_position:
            max_price = max(max_price, close_arr[i])
            trailing_stop = max_price - stop_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else -np.inf
            estructura_perdida = (
                not np.isnan(donchian_mean_arr[i]) and close_arr[i] < donchian_mean_arr[i]
            )
            tiempo_agotado = (i - entry_idx) >= hold_max

            salida = (close_arr[i] <= trailing_stop) or estructura_perdida or tiempo_agotado

            if salida:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                max_price = -np.inf
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            max_price = close_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits