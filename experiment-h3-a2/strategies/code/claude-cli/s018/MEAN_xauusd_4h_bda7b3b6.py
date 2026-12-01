import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_cierre": (2, 12, "int"),
    "k_ext": (0.3, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "n_banda": (10, 60, "int"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, n_barras_cierre, k_ext, n_vol, n_banda, hold_bars):
    close = df["close"]

    # Retorno acumulado sobre las últimas n_barras_cierre barras (backward-looking).
    ret_n = close.pct_change(n_barras_cierre)

    # Marca las barras de viernes (última sesión de la semana en curso).
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_friday = dow == 4

    # Se materializa el retorno del viernes solo en esas barras y se arrastra
    # hacia delante (ffill) hasta el próximo viernes: nunca usa datos futuros,
    # solo propaga el último valor ya conocido.
    friday_ext = ret_n.where(is_friday).ffill()

    # Volatilidad reciente de ese mismo retorno de n_barras_cierre barras,
    # también materializada en viernes y arrastrada hacia delante.
    vol_n = ret_n.rolling(n_vol, min_periods=max(5, n_vol // 3)).std()
    friday_vol = vol_n.where(is_friday).ffill()

    # Banda de rango sobre el precio (media +/- desviación), backward-looking.
    sma_banda = close.rolling(n_banda, min_periods=n_banda).mean()
    std_banda = close.rolling(n_banda, min_periods=n_banda).std()
    banda_inferior = sma_banda - std_banda

    # Media corta usada para la salida por retorno a la media.
    sma_exit = close.rolling(n_barras_cierre, min_periods=n_barras_cierre).mean()

    # Identificador de semana ISO para detectar la primera barra de cada
    # semana nueva usando solo la barra anterior (shift(1), pasado puro).
    iso = df.index.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=df.index,
    )
    nueva_semana = (week_id != week_id.shift(1)).astype(float)
    nueva_semana.iloc[0] = 0.0

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["friday_ext"] = friday_ext
    out["friday_vol"] = friday_vol
    out["sma_banda"] = sma_banda
    out["banda_inferior"] = banda_inferior
    out["sma_exit"] = sma_exit
    out["nueva_semana"] = nueva_semana
    return out


def generate_signals(df, n_barras_cierre, k_ext, n_vol, n_banda, hold_bars):
    ind = indicators(df, n_barras_cierre, k_ext, n_vol, n_banda, hold_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = (
        ind["friday_ext"].notna()
        & ind["friday_vol"].notna()
        & (ind["friday_vol"] > 0)
        & ind["banda_inferior"].notna()
    )

    # (a) extensión bajista del viernes más allá de k_ext desviaciones típicas
    cond_extension = ind["friday_ext"] < -k_ext * ind["friday_vol"]
    # (b) filtro de banda de rango: no comprar en ruptura estructural bajista
    cond_banda = close > ind["banda_inferior"]
    # disparo solo en la primera barra de la semana siguiente al viernes
    cond_nueva_semana = ind["nueva_semana"] > 0.5

    raw_entry = (cond_extension & cond_banda & cond_nueva_semana & valid).to_numpy()
    sma_exit = ind["sma_exit"].to_numpy()
    close_arr = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            exit_now = False
            if not np.isnan(sma_exit[i]) and close_arr[i] > sma_exit[i]:
                exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits