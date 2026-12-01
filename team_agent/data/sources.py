"""Sitios curados para la búsqueda web del Researcher.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, sección
4.[2] RESEARCHER. Idénticos para todos los equipos.

LA FECHA DE CORTE ES LA DEL TRAMO DE EVALUACIÓN, NO LA DEL PERÍODO ENTERO
    El riesgo no es que una idea sea reciente: es que se **supiera que
    funcionaba** mirando los datos con los que después la vamos a juzgar. Una
    idea publicada en 2023 se publicó porque alguien demostró que funcionaba
    con datos hasta ~2022, así que probarla sobre 2022-2026 la confirma en vez
    de ponerla a prueba. Eso la partición no lo detecta: protege contra ajustar
    parámetros al futuro, no contra **elegir la idea** sabiendo el futuro.

    Pero el corte no tiene que ser el inicio del período: basta con que sea
    anterior al **tramo de evaluación**. Una idea conocida en 2021 pudo
    seleccionarse mirando 2018-2021 —que es nuestro tramo de ajuste, donde de
    todos modos se ajustan los parámetros y no se juzga nada— y sigue siendo
    una prueba honesta sobre 2022-2026.

    El tramo de evaluación más temprano de los 20 instrumentos empieza el
    2022-03-30, así que 2022-01-01 deja tres meses de margen
    (decisions/0065).

    La contrapartida se asume: el tramo de ajuste queda contaminado respecto a
    la selección de la idea. Se acepta porque ese tramo nunca fue la prueba —su
    trabajo es elegir parámetros— y porque los gates que deciden viven casi
    todos en el tramo de evaluación: estrés de costes, monkey test, referencia
    sin habilidad y conteo de operaciones.

LO QUE ESTO NO ARREGLA
    El modelo sabe, por su entrenamiento, qué anomalías anteriores
    sobrevivieron después y cuáles se murieron. Ninguna fecha de corte lo
    impide, y es una limitación inherente a usar LLMs que la tesis declara en
    vez de omitir.
"""

# Fecha de corte para el conocimiento que el Researcher puede usar. Anterior al
# tramo de evaluación más temprano (2022-03-30), con margen.
IDEAS_ANTERIORES_A = "2022-01-01"

RESEARCHER_SOURCES = [
    # Estrategias académicas y cuantitativas
    "https://www.quantconnect.com/tutorials",
    "https://quantpedia.com/strategies",
    "https://arxiv.org/list/q-fin/recent",
    "https://github.com/topics/algorithmic-trading",
    # Noticias para orientar el tipo de estrategia (no para el backtest)
    "https://www.reuters.com/markets",
    "https://seekingalpha.com",
    "https://fred.stlouisfed.org",
    # Comunidad
    "https://www.reddit.com/r/algotrading",
    "https://www.reddit.com/r/investing",
    # Fundamentals
    "https://www.macrotrends.net",
    "https://www.sec.gov/cgi-bin/browse-edgar",
]

# Split Researcher: 70% web (~11 ideas) / 30% self-generated (~4 ideas) sobre 15 ideas.
WEB_IDEA_RATIO = 0.70
IDEAS_PER_SESSION = 15
