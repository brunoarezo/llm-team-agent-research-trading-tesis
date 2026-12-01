import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada_min": (600, 1080, "int"),   # minuto del dia (hora servidor) de la ventana previa a la fijacion; ancla en bloques de 30min
    "umbral_ret": (0.1, 2.0, "float"),        # multiplo del ATR% que debe superar el retorno negativo acumulado del dia
    "atr_n": (5, 30, "int"),                  # barras para el rango verdadero medio (ATR)
    "hold_bars": (1, 12, "int"),              # barras que se mantiene la posicion tras la entrada
    "stop_mult": (0.5, 4.0, "float"),         # multiplo del ATR de entrada para el stop de proteccion
}


def indicators(df, hora_entrada_min, umbral_ret, atr_n, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    day_key = df.index.normalize()
    day_open = open_.groupby(day_key).transform("first")
    ret_acum = (close - day_open) / day_open

    minuto_dia = df.index.hour * 60 + df.index.minute
    entry_slot = (int(hora_entrada_min) // 30) * 30
    ventana = pd.Series(minuto_dia == entry_slot, index=df.index)

    umbral_val = -umbral_ret * atr_pct
    weak_start = ret_acum < umbral_val

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["day_open"] = day_open
    out["ret_acum"] = ret_acum
    out["minuto_dia"] = minuto_dia
    out["entry_slot"] = entry_slot
    out["ventana"] = ventana.astype(int)
    out["umbral_val"] = umbral_val
    out["weak_start"] = weak_start.astype(int)
    return out


def generate_signals(df, hora_entrada_min, umbral_ret, atr_n, hold_bars, stop_mult):
    ind = indicators(df, hora_entrada_min, umbral_ret, atr_n, hold_bars, stop_mult)

    ventana = ind["ventana"].astype(bool)
    weak_start = ind["weak_start"].astype(bool)
    entries_raw = (ventana & weak_start).to_numpy()

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    i = 0
    idxs = np.where(entries_raw)[0]
    for i in idxs:
        if in_position:
            # ya hay una posicion abierta cubriendo esta barra, se ignora la nueva senal
            continue
        entry_price = close[i]
        atr_entry = atr[i]
        if np.isnan(atr_entry):
            continue

        entries_arr[i] = True
        in_position = True
        stop_price = entry_price - stop_mult * atr_entry

        end = min(i + hold_bars, n - 1)
        exit_idx = end
        for j in range(i + 1, end + 1):
            if close[j] < stop_price:
                exit_idx = j
                break
        exits_arr[exit_idx] = True
        in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits