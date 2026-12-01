"""Universo de instrumentos y fecha de inicio utilizable de cada uno.

Fuente: decisions/0011 (universo) y decisions/0013 (período).

**Todos los instrumentos arrancan en 2018-01-01**, aunque FX y metales tengan
histórico limpio desde 2006. Igualar el período elimina el problema que tenía
el diseño anterior: con in-sample maximal, un 4h sobre oro daba 256 operaciones
y uno sobre Nasdaq 50, porque los índices solo tenían 3 años de histórico
utilizable. Medido sobre 2018+, todas las clases producen conteos equivalentes.

2018 es aceptable como inicio incluso para los índices: está al 90% de la
densidad de barras de 2019-2026, frente al 66% de 2016-2017, y con un único
bloque in-sample la deriva queda confinada al primer año.

PRE-REGISTRO: el calendario es parametrizable por instrumento, los umbrales de
calidad no. Mover una fecha de inicio nunca puede relajar un gate
(decisions/0006).
"""

from dataclasses import dataclass


# Inicio del período experimental, idéntico para todos (decisions/0013).
EXPERIMENT_START = "2018-01-01"

# El in-sample es la primera mitad del período y el out-of-sample la segunda.
IS_FRACTION = 0.50


@dataclass(frozen=True)
class Instrument:
    symbol: str
    asset_class: str
    start: str  # = EXPERIMENT_START; se conserva por instrumento por si más adelante se diferencia
    # Todos lo tienen desde que la fuente primaria es el broker
    # (decisions/0037). Se conserva el campo porque el prompt lo declara y
    # porque una fuente futura podria no traerlo.
    has_volume: bool
    # `nucleo`: los 19 con 180 sesiones de referencia del control.
    # `ampliacion`: los que entraron después (decisions/0131); las dos fábricas
    # los ven, pero la comparación mesa-control se hace sobre el núcleo.
    cohort: str = "nucleo"


# 19 instrumentos del núcleo (bróker, fuente primaria desde decisions/0037;
# Dukascopy pasa a ser el control de robustez) + 16 de la ampliación
# (decisions/0131), también del bróker.
# Descartados stoxx50e y spa35: 52-62% de barras planas en todo el histórico por
# su sesión corta, exigirían filtrado de sesión a cambio de poca diversificación.
UNIVERSE: tuple[Instrument, ...] = (
    # FOREX
    Instrument("eurusd", "forex", "2018-01-01", True),
    Instrument("gbpusd", "forex", "2018-01-01", True),
    Instrument("usdjpy", "forex", "2018-01-01", True),
    Instrument("usdchf", "forex", "2018-01-01", True),
    Instrument("usdcad", "forex", "2018-01-01", True),
    Instrument("audusd", "forex", "2018-01-01", True),
    Instrument("nzdusd", "forex", "2018-01-01", True),
    Instrument("eurjpy", "forex", "2018-01-01", True),
    Instrument("gbpjpy", "forex", "2018-01-01", True),
    Instrument("audjpy", "forex", "2018-01-01", True),
    Instrument("eurgbp", "forex", "2018-01-01", True),
    # Índices
    Instrument("sp500", "index_us", "2018-01-01", True),
    Instrument("ndx", "index_us", "2018-01-01", True),
    # `mes` estaba aqui y era el MISMO archivo que sp500, byte a byte, en
    # las dos fuentes: 584.684 filas identicas y correlacion 1,0. Contarlo
    # aparte habria duplicado un instrumento y hecho pasar por
    # diversificacion lo que era la misma serie (decisions/0037).
    Instrument("gdaxi", "index_intl", "2018-01-01", True),
    Instrument("ni225", "index_intl", "2018-01-01", True),
    # Metales
    # El broker arranca el oro cuatro meses mas tarde que el resto.
    Instrument("xauusd", "metals", "2018-05-10", True),
    Instrument("xagusd", "metals", "2018-01-01", True),
    # Energía
    Instrument("xbrusd", "energy", "2018-01-01", True),
    Instrument("xtiusd", "energy", "2018-01-01", True),
    # --- Ampliación (decisions/0131) ---
    # Acciones de EE. UU. (CFD): solo hay barras en la sesión regular.
    Instrument("nvda", "stocks_us", "2018-01-01", True, "ampliacion"),
    Instrument("aapl", "stocks_us", "2018-01-01", True, "ampliacion"),
    Instrument("msft", "stocks_us", "2018-01-01", True, "ampliacion"),
    Instrument("tsla", "stocks_us", "2018-01-01", True, "ampliacion"),
    Instrument("amzn", "stocks_us", "2018-01-01", True, "ampliacion"),
    Instrument("jpm", "stocks_us", "2018-01-01", True, "ampliacion"),
    # El bróker tiene QQQ desde mayo de 2018.
    Instrument("qqq", "stocks_us", "2018-05-07", True, "ampliacion"),
    # Crypto (CFD del bróker): 24/7 desde 2021. ETH/XRP/LTC, BNB, ADA y SOL arrancan en 2021-22:
    # su fecha de inicio es la de su historia, no la del período común.
    # BTC: barras M5 desde 2017, pero sin fines de semana hasta 2020.
    Instrument("btcusd", "crypto", "2018-01-01", True, "ampliacion"),
    # ETH, XRP y LTC: antes de 2021-03 el terminal solo tiene ~1 barra por dia
    # (2018-19) y barras horarias sintetizadas (2020); el M5 real y completo
    # empieza en marzo de 2021 (decisions/0133).
    Instrument("ethusd", "crypto", "2021-03-01", True, "ampliacion"),
    Instrument("xrpusd", "crypto", "2021-03-01", True, "ampliacion"),
    Instrument("ltcusd", "crypto", "2021-03-01", True, "ampliacion"),
    Instrument("bnbusd", "crypto", "2021-06-15", True, "ampliacion"),
    Instrument("adausd", "crypto", "2021-06-15", True, "ampliacion"),
    Instrument("solusd", "crypto", "2022-03-14", True, "ampliacion"),
    # Índices que faltaban.
    Instrument("us30", "index_us", "2018-01-01", True, "ampliacion"),
    Instrument("uk100", "index_intl", "2018-01-01", True, "ampliacion"),
)

COHORTS = ("nucleo", "ampliacion")
NUCLEO: tuple[str, ...] = tuple(i.symbol for i in UNIVERSE if i.cohort == "nucleo")
AMPLIACION: tuple[str, ...] = tuple(i.symbol for i in UNIVERSE if i.cohort == "ampliacion")

BY_SYMBOL = {i.symbol: i for i in UNIVERSE}

# Instrumentos sobre los que una estrategia basada en volumen es construible.
# Desde decisions/0037 la fuente primaria (bróker) trae volumen para los 35, así
# que hoy son todos; se deriva del campo `has_volume`, no de una lista.
WITH_VOLUME = tuple(i.symbol for i in UNIVERSE if i.has_volume)
