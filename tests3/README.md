# Tests de construcción

Esta guía reúne los criterios de cobertura, organización y escritura de los
tests de construcción de la migración en `tests3`. Consultar también las
instrucciones de desarrollo de `AGENTS.md` en la raíz del repositorio.

El [archivo Student-t](integration/construction/scalar_response_scalar_parameters/test_family_t.py)
muestra cómo cubrir las particularidades de una nueva familia con pocos casos.
El [archivo gaussiano](integration/construction/scalar_response_scalar_parameters/test_family_gaussian.py)
contiene la cobertura amplia de las features compartidas. El
[catálogo gaussiano](../tests_gaussian_models.md) describe los modelos que dieron
origen a esos casos. Sus IDs sirven para organizar el catálogo.

El [spec de familias con respuesta y parámetros escalares](TODO.md) enumera las
familias de `scalar_response_scalar_parameters/`, sus casos propuestos y qué
verificar en cada referencia PyMC.

El [spec de familias con respuesta escalar y parámetros vectoriales](integration/construction/scalar_response_vector_parameters/TODO.md)
propone la cobertura de Categorical, las ordinales y el caso de riesgos
competitivos.

## Dónde va cada caso

Agrupar los modelos por las dimensiones de la respuesta y de los parámetros de la verosimilitud. Las dimensiones se cuentan por observación. Un `sigma` distinto por fila sigue siendo un parámetro escalar.

```text
tests3/
    integration/
        construction/
            scalar_response_scalar_parameters/
                test_family_gaussian.py
                test_family_t.py
            helpers.py
```

Dentro de cada carpeta, poner los casos de una familia en su archivo `test_family_*.py`. Por ejemplo, los casos de Bernoulli pueden ir en `test_family_bernoulli.py` dentro de la misma carpeta. Para una respuesta escalar con parámetros vectoriales, como Categorical, la carpeta sería `scalar_response_vector_parameters/`. Para una respuesta vectorial con parámetros vectoriales, como Multinomial, sería `vector_response_vector_parameters/`.

Las familias de cura comparten [`test_families_cure.py`](integration/construction/scalar_response_scalar_parameters/test_families_cure.py), que reúne los casos, los datos y la comparación del logp bajo censura. Las familias ordinales comparten [`test_families_ordinal.py`](integration/construction/scalar_response_vector_parameters/test_families_ordinal.py). Usar `test_families_*.py` cuando un archivo agrupa varias familias.

## Cobertura de cada familia

Los casos gaussianos cubren en profundidad la construcción compartida por las
familias de respuesta escalar con parámetros escalares. Incluyen términos comunes
y grupales, contrastes, smooths, HSGP, expresiones nonlinear, enlaces y mecanismos
de observación.

Para agregar otra familia, elegir unos pocos modelos que cubran sus parámetros,
priors, enlaces y particularidades de construcción. Aprovechar la cobertura
gaussiana de las features compartidas. Evitar repetir el catálogo completo o
generar el producto cartesiano de todas las opciones. Agregar una variante cuando
ejercite una ruta de construcción diferente.

Por ejemplo, Student-t cubre grados de libertad y escala fijos, ambos con priors
por defecto, cada uno modelizado con el otro fijo y ambos modelizados mediante
fórmulas. Cada caso se compara con una referencia explícita en PyMC.

## Elegir los casos de una nueva familia

Revisar primero las dimensiones de la respuesta y de sus parámetros por
observación. Dentro de cada superfamilia, elegir una o más familias
representativas para las features compartidas y agregar modelos para las
traducciones propias de las otras familias.

Elegir variantes a partir de un modelo concreto. Repetir una combinación cuando
cambie el grafo que construye Bambi. Por ejemplo, un efecto grupal con un eje de
categorías requiere cobertura adicional a la de un coeficiente escalar. Repartir
las variantes nonlinear entre los casos según el parámetro modelizado y el uso de
sus coeficientes. Para potentials, elegir una restricción que tenga sentido en
el modelo, como pendientes ordenadas.

Usar el siguiente mapa para revisar la cobertura acumulada de las superfamilias.
Distribuir sus puntos entre familias y casos según las rutas de construcción que
ejerciten.

- Familias
    - respuesta 0d, parametros 0d. Gaussiana para probar términos
        - Bernoulli con respuesta numérica o categórica y nivel de éxito explícito
        - Poisson para conteos y para el caso con offset
        - Gamma o Beta para ver cómo Bambi pasa sus parámetros a PyMC
    - respuesta 0d, parametros 1d
        - Categorical, con coeficientes para K - 1 categorías y probabilidades para K
        - Cumulative, con un predictor escalar y puntos de corte. Las otras ordinales tienen su propia forma de calcular las probabilidades
        - Ordered stereotype (osm), con alpha y delta y sus respectivas dimensiones
        - Exponencial con `risks(time, status, cause) ~ x`, dos causas y censura derecha. La fórmula agrega un eje de causas a los parámetros. Comparar sus coordenadas, la tasa por causa y el logp de los eventos y de las filas censuradas.
    - respuesta 1d, parametros 1d
        - Multinomial, con coeficientes para K - 1 categorías
        - Dirichlet-multinomial, con coeficientes para las K categorías
    - Un caso de cada traducción particular que haga Bambi. Student-t o Laplace comparten la cobertura de términos con Gaussiana
    - Hurdle, zero-inflated y cure. Ver cómo entran los parámetros de mezcla y probar al menos uno con fórmula propia
    - Familia, likelihood y link definidos por el usuario
- Links
    - Default, uno alternativo y un dict de links por parámetro
    - En un modelo con más de un predictor, mirar que cada link se aplique al parámetro que corresponde
    - Para los casos de términos alcanza con pocos links. Probar el resto por separado
- Parámetros
    - Parent con fórmula y los otros parámetros con prior o valor fijo
    - Fórmulas para uno o más parámetros no parent (ej. `sigma ~ x` y `nu ~ z` en Student-t)
    - Parámetros vectoriales con sus dims y coords. Separar el eje de observaciones del de categorías, puntos de corte o causas
- Términos
    - Comun
        - solo intercepto, sin intercepto y sin predictores (`y ~ 0`)
        - numerico y categorico por separado
        - numerico:numerico
        - numerico:categorico (no importa orden)
        - categorico:categorico
        - categórico con y sin intercepto, con nivel de referencia explícito y con otros contrastes (`C()`, `T()`, `S()`)
        - centrar predictores o no, y ver el intercepto que queda en el modelo
    - Group-specific
        - 1 | cat
        - 1 + num | cat
        - 0 + num | cat
        - 1 + cat | cat
        - 0 + cat | cat
        - num:num | cat
        - 1 + num | cat:cat
        - grupos cruzados en dos términos y grupos anidados (un caso de cada uno)
        - el mismo predictor como término común y group-specific
        - parametrización centrada y no centrada, también cuando se configura por parámetro o por prior
        - denso y sparse, al menos un caso con parámetro escalar y otro con eje de categorías
    - Offset
        - Elegir una familia y un ejemplo donde el offset tenga sentido, como Poisson para tasas.
        - por ejemplo `offset(log(exposure))` con link log. Ver que se suma al predictor con coeficiente fijo de 1
    - HSGP
        - un predictor o varios, sin grupos y con `by`
        - con `by`, compartir la covarianza (`share_cov`) o tener una por grupo
        - isotrópico y anisotrópico cuando hay más de un predictor
        - ExpQuad, Matern32 y Matern52
        - `m` escalar o por predictor. `L` dado o calculado a partir de `c`, con valores por predictor y por grupo
        - coeficientes centrados o no centrados, `drop_first` y escalado de los predictores
        - priors para los parámetros de covarianza o valores fijos
    - Smooths
        - `cr()` (cúbico natural), `cc()` (cúbico cíclico, con período) y `tp()` (thin plate)
        - con y sin centrado, ver qué pasa con las partes constante y lineal y con la parte penalizada
        - con `by`, prior de curvatura compartido o por grupo. Ver que respete el orden de los niveles
        - bases con `df` o nudos explícitos donde corresponda, y priors para cada parte del smooth
    - Transformaciones en términos comunes
        - `center()`, `scale()`, `log()` y expresiones dentro de `I()`
        - términos que generan varias columnas (`c()`, `poly()`, `bs()`). Mirar la matriz y los coeficientes que les corresponden
        - regresión por tramos con una columna bisagra armada de antemano o con una función pasada en `extra_namespace` (ej. `maximum(x - corte, 0)`)
- Nonlinear
    - Nonlinear para parámetros (i.e. para predecir mu)
    - Nonlinear en parametros no parent y una fórmula que dependa de otro parámetro (ej. `sigma` depende de `mu`)
    - Coeficientes con prior directo y coeficientes con fórmula propia
    - Nonlinear que dependen de covariables
        - common
        - group specific
        - y algunas mezclas entre ellos
    - Un predictor que sume términos comunes y una expresión `nl(...)`, con el link aplicado una vez a la suma
    - Una expresión que dependa de un parámetro vectorial para ver cómo se alinean las dimensiones
- Transformaciones de respuesta
    - Elegir el mecanismo de observación según la verosimilitud del caso
    - `censored()`, con censura izquierda, derecha y observaciones sin censura
    - `truncated()` y `constrained()`, con uno o dos límites. Ver límites fijos y por observación donde corresponda
    - `risks()` (competing risks), con varias causas y censura
    - `weighted()`, con pesos distintos por observación
    - `prop()` para éxitos y ensayos en binomial, con ensayos fijos o por observación
    - `counts()` para multinomial y dirichlet-multinomial, con el total inferido o dado en `n`
- Priors, aliases y potentials
    - Priors por defecto con y sin `auto_scale`, priors explícitos y parámetros fijos
    - Hiperpriors en términos comunes y grupales, y priors con transformaciones (ej. puntos de corte ordenados)
    - `set_priors()` y reconstrucción. Ver también la precedencia de un prior del término sobre el prior general
    - `set_alias()` para respuesta, términos, parámetros e hiperpriors. Ver también el nombre de las dims donde corresponda
    - `potentials` sobre una variable o sobre varias
- Datos y casos que tienen que fallar
    - `categorical=` para columnas numéricas que queremos tratar como factores
    - Filas con NA en la respuesta o en un predictor, también de una fórmula auxiliar. Ver qué filas quedan con `dropna=True`
        - Las validaciones que fallan antes de construir el modelo se prueban directamente en Bambi con `pytest.raises`.
    - Fórmula, respuesta, link o prior inválidos. Dependencias cíclicas en nonlinear y opciones incompatibles de HSGP o smooths

## Cómo escribir el test

- Una clase `Test...` por caso, con dos métodos para definir los modelos. Nombrar la clase por las features de Bambi que cubre, como `TestDistributionalScale`. Las clases heredan `test_bambi_matches_pymc` de `ModelComparison`, definido en `integration/construction/helpers.py`, e indican el nombre de la fixture en el atributo `data_fixture`.
- En `make_bambi_model(data)`, escribir la fórmula y los priors con la API de Bambi. Devolver el modelo para que el test llame a `build()`.
- En `make_pymc_model(data)`, preparar las coordenadas, los arrays y los valores fijos antes de entrar a `with model`. Para calcular las bases, usar las mismas transformaciones que usa Bambi en la fórmula. Dentro del bloque, construir la referencia en PyMC a partir de la especificación del caso, registrando los datos, priors, determinísticas y verosimilitud.
- Escribir las referencias PyMC paso a paso. Usar variables intermedias para los cambios de forma, productos matriciales y bloques de parámetros de los priors antes de pasarlos a otras llamadas.
- El test compartido obtiene los datos de la fixture, prepara los dos modelos y llama a `model.build()`. Luego compara `model.backend.model` con la referencia mediante `assert_equivalent_model` y verifica las etiquetas de las coordenadas.
- Si los grafos difieren por operaciones neutras que agrega la construcción, aplicar la misma canonicalización a copias de ambos. Para una respuesta definida con `pm.CustomDist`, comparar el logp simbólico de la respuesta observada, ya que PyMC crea un tipo de operador distinto en cada construcción. La comparación se hace antes de ajustar, predecir o compilar densidades y gradientes.
- Cuando `pm.Censored` envuelve una distribución personalizada, comparar el logp simbólico de la observación censurada en un test específico del caso. Conservar la comparación de los datos, priors, determinísticas, dimensiones y coordenadas.
- Reusar los datos de tests. Los archivos se cargan completos desde `tests/data/` con `tests.helpers.DATA_DIR`. Si ya hay una fixture adecuada, compartirla a través del `conftest.py` más próximo. Si un caso requiere una transformación propia, definir una fixture en su clase. Por ejemplo, la fixture de `TestDistributionalScale` toma dos columnas de `data_n100` y las renombra para que ambos modelos reciban el mismo DataFrame.

## Convenciones de escritura

Usar nombres de clase y comentarios breves en inglés que describan las features
testeadas. Por ejemplo, `TestCenteredMaternHSGP` identifica la covarianza y la
parametrización. Mantener los IDs del catálogo en el documento del catálogo.
Ordenar los casos por las features que cubren, junto a los modelos relacionados.

Escribir una asignación por línea. Dar nombres descriptivos a los pasos
intermedios y separar los cambios de forma, concatenaciones, productos matriciales
y enlaces antes de registrar las determinísticas. Definir los priors, interceptos
y efectos no centrados explícitamente en cada referencia PyMC. El helper compartido
se encarga de construir y comparar los modelos.

Reutilizar las transformaciones de Bambi y Formulae para preparar las bases de
splines, polinomios y HSGP. Crear instancias propias de esas transformaciones en
la referencia. Construir los priors y el grafo de PyMC a partir de la
especificación del caso.

Revisar las dimensiones antes de agregar `flatten()` o `reshape()`. Un vector de
coeficientes ya tiene la forma necesaria para un producto matriz-vector.
Conservar las conversiones que alinean coeficientes con varios ejes y sus
columnas de diseño. Los tipos y tamaños de los nodos también forman parte de la
comparación del grafo. Por ejemplo, `shape=()` puede ser necesario para reproducir
el tamaño escalar explícito que construye Bambi.

Bambi captura variables locales y globales del namespace donde se llama a
`Model`. Usar ese mecanismo cuando alcance y `extra_namespace` cuando el caso
necesite aportar símbolos explícitamente.

## Preparar los datos

Reutilizar fixtures existentes y leer archivos completos desde `tests/data/` con
`tests.helpers.DATA_DIR`. Guardar allí cualquier dataset nuevo antes de
implementar el caso y documentar su procedencia. Aplicar dentro de la fixture o
del caso los filtros que forman parte del modelo, como el intervalo de inclusión
de una respuesta truncada.

Conservar los faltantes en los archivos originales. En los casos con
`dropna=True`, preparar la referencia con las filas completas para todas las
variables que intervienen en la respuesta y en las fórmulas de sus parámetros.
Comprobar la alineación mediante los datos y coordenadas del modelo de referencia.

## Datos de los casos gaussianos

`tests/data/` contiene copias completas de `body_fat.csv`, `bmi.csv`, `mcycle.csv` y
`shooter.csv` de `docs/notebooks/data/`. La fixture de shooter lee
`.` como tiempo faltante y calcula `rate = 1000 / time`, igual que en la
notebook de shooter.

`rrr_long.csv` también viene de `docs/notebooks/data/` y conserva los
faltantes. `sleepstudy.csv` es el archivo que carga
`bmb.load_data("sleepstudy")` en la notebook de privación de sueño.

`weather_smooth.csv` contiene las 480 observaciones que simula
`docs/notebooks/smooth_examples.ipynb` con semilla 42.

`puromycin.csv` y `orange.csv` son los archivos completos que carga la
notebook `docs/notebooks/nonlinear_expressions.ipynb` con
`bmb.load_data("puromycin")` y `bmb.load_data("oranges")`.

## Cómo correrlos

```bash
pixi run -e dev pytest tests3
pixi run -e dev pytest tests3/integration/construction/scalar_response_scalar_parameters/test_family_t.py
```

Los archivos de tests siguen el patrón de descubrimiento estándar de pytest.

Durante esta migración, verificar los cambios ejecutando `tests3`. Para seleccionar
un caso, usar su nombre de clase con `-k`. Los comandos del agente deben aplicar
la configuración de cachés de `AGENTS.md` y la opción de caché de pytest allí
indicada. Ejecutar Black sobre los archivos Python modificados.

Al entregar el trabajo, indicar los casos agregados, las verificaciones realizadas
y cualquier limitación pendiente.
