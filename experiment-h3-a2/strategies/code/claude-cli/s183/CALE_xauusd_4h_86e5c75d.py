import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: prima de tenencia del dia de la semana en XAUUSD 4h
# Compra el tramo martes -> miercoles (tenencia fija en barras de 4h),
# solo si el precio no esta sobreextendido por encima de su media movil.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_ma": (5, 40, "int"),          # ventana de la media movil de referencia
    "techo_ext": (0.0, 0.08, "float"),  # techo de sobreextension permitido (%)
    "hold_bars": (2, 12, "int"),     # barras de 4h que se mantiene la posicion
    "hora_entrada": (0, 23, "int"),  # hora (bucket de 4h) del martes para entrar
}


def indicators(df, n_ma, techo_ext, hold_bars, hora_entrada):
    """Valores continuos intermedios usados por generate_signals.

    Todo se calcula con barras ya cerradas: la media movil y el ultimo close
    se desplazan una barra (shift(1)) para que, en el momento de decidir la
    entrada de la barra actual, solo se use informacion de barras previas
    ya cerradas.
    """
    close = df["close"]

    sma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # Desplazamos una barra: en el instante de la barra actual, lo unico
    # disponible es el close y la media de la barra anterior (ya cerrada).
    close_prev = close.shift(1)
    sma_prev = sma.shift(1)

    techo = sma_prev * (1.0 + techo_ext)
    ratio_ext = close_prev / sma_prev - 1.0

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["close_prev"] = close_prev
    out["techo"] = techo
    out["ratio_ext"] = ratio_ext
    return out


def generate_signals(df, n_ma, techo_ext, hold_bars, hora_entrada):
    ind = indicators(df, n_ma, techo_ext, hold_bars, hora_entrada)
    idx = df.index
    n = len(idx)

    # Bucket de hora valido para barras de 4h: 0,4,8,12,16,20
    hora_bucket = (int(hora_entrada) // 4) * 4

    dow = idx.dayofweek            # martes = 1
    day_mask = (dow == 1)
    hour_mask = (idx.hour == hora_bucket)

    # Filtro de no-sobreextension usando solo datos de barras ya cerradas.
    not_overext = ind["close_prev"] < ind["techo"]
    has_data = ind["sma_prev"].notna() & ind["close_prev"].notna()

    entries = day_mask & hour_mask & not_overext.to_numpy() & has_data.to_numpy()
    entries = pd.Series(entries, index=idx).fillna(False)

    # Salida: cerrar hold_bars barras de 4h despues de cada entrada.
    hold = int(hold_bars)
    exits_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + hold
        if exit_pos < n:
            exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits