"""Asignación de modelos por rol, por equipo.

Los 4 equipos comparten exactamente el mismo grafo de agentes
(`team_agent.graph`) — lo único que cambia entre ellos es qué modelo ocupa
cada rol.

UN EQUIPO ES UNA FAMILIA, NO UN MODELO
    "Team Kimi" significa **la familia de Moonshot**, no un modelo suelto de
    Moonshot repetido ocho veces. Cada rol recibe la gama que le corresponde
    por su trabajo: el Coder escribe código, así que va a la gama de código;
    los roles de juicio van a la gama de razonamiento.

    Es lo que haría cualquiera construyendo esto de verdad — nadie paga el
    modelo más caro para las ocho tareas — y hace que la comparación entre
    equipos sea entre lo mejor que da cada proveedor, en lugar de entre un
    modelo arbitrario de cada casa.

    La contrapartida es que hay que declararlo: al leer un resultado de "Team
    Kimi" tiene que poder verse qué gama ocupaba cada rol. Esta tabla es esa
    declaración, y entra en el hash de pre-registro.

QUÉ SIGUE SIENDO IDÉNTICO
    El prompt, la temperatura, el límite de tokens y el número de reintentos
    (`LLMConfig`), y el grafo entero. Si eso no fuera idéntico, la comparación
    no mediría lo que dice medir (decisions/0004).
"""

ROLES = [
    "orchestrator",
    "researcher",
    "coder",
    "optimizer",
    "evaluator",
    "challenger",
    "risk_manager",
    "portfolio_creator",
]

# El Optimizer y el Portfolio Creator son deterministas —Optuna y HRP— y no
# llaman a ningún modelo. Se listan para que la tabla cubra los ocho roles.
ROLES_SIN_MODELO = ("optimizer", "portfolio_creator")

# Roles cuyo trabajo es escribir código. Van a la gama de código de su familia.
ROLES_DE_CODIGO = ("coder",)

TEAM_MODEL_ASSIGNMENTS: dict[str, dict[str, str]] = {
    "claude": {role: "claude" for role in ROLES},
    "gpt": {role: "gpt-4o" for role in ROLES},
    # El Coder de Kimi va a la gama de código; el resto, a la de razonamiento.
    # Ver decisions/0034 para la medición que respalda la elección.
    "kimi": {
        **{role: "kimi-k3" for role in ROLES},
        "coder": "kimi-k2.7-code",
    },
    "mix": {
        "orchestrator": "claude",
        "researcher": "kimi-k3",
        "coder": "gpt-4o",
        "optimizer": "gpt-4o",
        "evaluator": "claude",
        "challenger": "claude",
        "risk_manager": "claude",
        "portfolio_creator": "gpt-4o",
    },
}

# Modelo de los pilotos. NO es parte del experimento: los pilotos existen para
# encontrar defectos del andamiaje, no para medir modelos, así que aquí sí
# conviene la gama más rápida y barata sin más consideraciones.
MODELO_PILOTO = "kimi-k2.7-code-highspeed"

# ML #1, #2 y #3 son idénticos en todos los equipos — no son parte de esta tabla.
