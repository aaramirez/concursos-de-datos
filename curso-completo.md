# Concursos de datos e IA

> Prepararse para los concursos de aprendizaje automático como los de Kaggle: leer la métrica, validar como el juez, cazar la fuga de datos, resolver cada familia de problemas (tabulares, series de tiempo, imágenes, texto, código con límites) y trabajar en equipo hasta la tabla privada.

Autor: Alexander A. Ramírez M.. Licencia: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/deed.es). Sitio: https://aaramirez.github.io/concursos-de-datos/

---

# Tabla de contenido

*Los 17 capítulos con sus secciones, sus laboratorios y sus prácticas.*

> Versión en Markdown de la página, para leerla con un asistente de IA. Los laboratorios y diagramas interactivos están en https://aaramirez.github.io/concursos-de-datos/temario.html.

## Parte 1 · El concurso por dentro

Antes de modelar: cómo funciona un concurso, qué premia la métrica, por qué la tabla pública engaña y con qué herramientas se trabaja.

### 01. Anatomía de un concurso de datos

Formato, reglas, envíos diarios, los dos envíos finales y las plataformas donde se compite.

- Qué es un concurso de datos: un problema, un conjunto de entrenamiento, uno de prueba sin respuestas y un juez
- Las plataformas: Kaggle, DrivenData, Zindi, AIcrowd y los concursos de congresos como NeurIPS
- Tipos de concurso: de aprendizaje, destacados, de investigación, de código y de la serie Playground
- Las reglas que importan: datos externos, modelos preentrenados, tamaño del equipo y código compartido
- Envíos por día, elección de los dos envíos finales y la fecha de fusión de equipos
- Medallas, progresión y premios: qué se gana y qué se entrega al ganar
- Leer la página de un concurso: descripción, datos, métrica, foro y cronograma

**Laboratorios**

- El concurso de juguete del curso: descarga los datos, sube un primer envío y mira tu puesto en la tabla pública
- Línea de tiempo interactiva de un concurso de tres meses: mueve el cursor y mira qué decisión toca en cada semana

**Prácticas**

- Únete en Kaggle a un concurso de la serie Playground y lee la pestaña de reglas completa. Qué observar: si se permiten datos externos, cuántos envíos por día hay y cuándo cierra la fusión de equipos.
- Revisa la tabla final de un concurso destacado cerrado. Qué observar: cuántos equipos cambiaron de puesto entre la tabla pública y la privada.

**La técnica que te llevas:** Leer las reglas y el cronograma antes del primer modelo: deciden lo que se puede hacer.

### 02. Problemas de optimizar la métrica

Cada métrica premia algo distinto: se optimiza la del juez, no la que es cómoda.

- Cómo reconocerlo: la métrica de la pestaña de evaluación no coincide con la pérdida del modelo
- Métricas de probabilidad: *log loss*, Brier y por qué las predicciones extremas se castigan
- Métricas de orden: AUC y Gini, donde solo importa el ranking
- Métricas de regresión con trampa: RMSLE, MAPE, SMAPE y el error ponderado
- Métricas de concurso: *quadratic weighted kappa*, MAP@k, Dice e IoU
- Optimizar la métrica: pérdida equivalente, transformar el objetivo o posprocesar las predicciones
- Problemas resueltos: de RMSLE con `log1p` a umbrales que maximizan F1
- Errores típicos y simulacro: entrenar con la pérdida equivocada durante tres semanas

**Laboratorios**

- Mueve las predicciones de cinco ejemplos y mira cómo cambian *log loss*, AUC y exactitud a la vez
- Umbral óptimo: desliza el umbral y busca el máximo de F1 y de *kappa*

**Prácticas**

- Implementa en un cuaderno de Kaggle la métrica de un concurso cerrado y compárala con la puntuación que da el juez a un envío. Qué observar: si tu métrica local reproduce la del juez con todos los decimales.

**La técnica que te llevas:** Escribir la métrica del juez en local antes de modelar y optimizar contra ella.

### 03. Problemas de sobreajuste a la tabla pública

El *shake-up*: por qué la tabla pública es una muestra pequeña y ruidosa de la prueba.

- Cómo se parte el conjunto de prueba: la parte pública y la parte privada
- Cuánto ruido tiene la tabla pública: tamaño de muestra y error estándar de la puntuación
- Sobreajustar a la tabla: elegir envíos por su puesto público
- El *shake-up*: casos de concursos donde el puesto 1 público cayó cientos de lugares
- Confiar en la validación local: la regla «confía en tu validación» (*trust your CV*)
- Elegir los dos envíos finales: uno seguro y uno arriesgado
- Errores típicos y simulacro: decidir el envío final con el reloj encima

**Laboratorios**

- Simulador de *shake-up*: cien equipos con el mismo modelo verdadero, mira cuánto se reordena la tabla al revelar la parte privada
- Tablero de puntaje: cambia el tamaño de la parte pública y mira cuánto vale una mejora de 0,001

**Prácticas**

- En un concurso cerrado de Kaggle, sube con envío tardío dos modelos que difieren poco y anota sus puntajes público y privado. Qué observar: si el orden de los dos modelos se mantiene en ambas tablas.

**La técnica que te llevas:** La tabla pública es un dato más, con su error; la decisión final la toma la validación local.

### 04. Las herramientas del concursante

Cuadernos, GPU gratuitas, la API de Kaggle, un registro de experimentos y una plantilla propia.

- Cuadernos de Kaggle y de Colab: GPU y TPU gratuitas, cuotas y sesiones que se cortan
- La API de Kaggle: descargar datos y subir envíos desde la terminal
- Una plantilla propia: lectura, pliegues, entrenamiento, predicción fuera de pliegue y envío
- Registrar experimentos: una hoja simple, MLflow o Weights & Biases
- Reproducibilidad: semillas, versiones de bibliotecas y el envío que se puede rehacer
- Velocidad: Polars, cuDF y muestras pequeñas para probar ideas rápido
- Git y cuadernos: cómo no perder el modelo que funcionaba

**Laboratorios**

- Arma tu plantilla: elige pliegues, modelo y métrica en un formulario y mira el código que resulta
- Registro de experimentos de juguete: diez corridas en una tabla, ordénalas y encuentra la que cambió el resultado

**Prácticas**

- Instala la API de Kaggle con `pip install kaggle`, descarga los datos de un concurso de aprendizaje y sube un envío con `kaggle competitions submit`. Qué observar: el mensaje que devuelve el juez y el envío en tu lista.

**La técnica que te llevas:** Una plantilla reproducible con predicciones fuera de pliegue: todo lo demás del curso se monta sobre ella.

## Parte 2 · Validar como el juez

La familia de problemas que decide más concursos que cualquier modelo: que la validación local se parezca a la prueba y que nada se filtre.

### 05. Problemas de desajuste entre validación y prueba

Elegir la partición que imita la prueba: al azar, por grupo, en el tiempo o adversarial.

- Cómo reconocerlo: la mejora local no se ve en la tabla pública
- Preguntas al enunciado: ¿la prueba es del futuro, de otros clientes, de otros hospitales?
- *KFold*, *StratifiedKFold*, *GroupKFold* y particiones en el tiempo, según el caso
- Validación adversarial: entrenar un modelo que distinga entrenamiento de prueba
- Correlación entre la validación y la tabla pública: graficarla envío por envío
- Problemas resueltos de dificultad creciente: datos con pacientes repetidos, con fechas y con cambio de distribución
- Errores típicos y simulacro: estratificar por la variable equivocada
- La teoría de la validación cruzada está en Aprendizaje automático

**Laboratorios**

- Partición al azar frente a partición por grupo: mira cómo una sobreestima el puntaje que da la prueba
- Validación adversarial en vivo: mueve el cambio de distribución y mira subir el AUC del clasificador entrenamiento contra prueba

**Prácticas**

- Corre validación adversarial sobre un concurso de la serie Playground de Kaggle. Qué observar: el AUC del clasificador y las variables que más lo delatan.

**La técnica que te llevas:** Elegir la partición preguntándose cómo se armó la prueba, y comprobarlo con validación adversarial.

### 06. Problemas de fuga de datos en el conjunto de validación

La información que no estaría disponible al predecir y que infla el puntaje local o el del juez.

- Cómo reconocerlo: un puntaje demasiado bueno para ser cierto
- Fuga en tu canal de procesamiento: escalar, imputar o codificar antes de partir los datos
- Codificación por el objetivo sin pliegues: la fuga más común en tabulares
- Fuga en los datos del concurso: identificadores, orden de filas, fechas de archivo y duplicados
- Problemas resueltos: encontrar la variable que se filtra con la importancia y con un modelo de una sola variable
- La ética de una fuga del concurso: reportarla en el foro o explotarla según las reglas
- Errores típicos y simulacro: auditar un canal de procesamiento en veinte minutos

**Laboratorios**

- Caza la fuga: un conjunto de datos con tres variables que se filtran; quítalas una a una y mira caer el puntaje a su valor real
- Codificación por el objetivo con y sin pliegues: compara el puntaje local y el de la prueba

**Prácticas**

- Busca en el foro de un concurso cerrado de Kaggle una discusión marcada como fuga de datos (*leak*). Qué observar: qué variable o propiedad de los datos se filtraba y qué decidieron los organizadores.

**La técnica que te llevas:** Todo lo que se aprende de los datos se aprende dentro del pliegue de entrenamiento.

## Parte 3 · Familias de problemas por tipo de dato

Cada tipo de dato trae su enunciado reconocible, su caja de herramientas y sus trampas.

### 07. Problemas de datos tabulares

*Gradient boosting*, ingeniería de variables por grupo y categorías con muchos valores.

- Cómo reconocerlo: filas y columnas, mezcla de numéricas y categóricas, sin texto ni imagen
- La línea base: LightGBM, XGBoost o CatBoost con parámetros por omisión
- Ingeniería de variables de concurso: agregados por grupo, conteos, diferencias y razones
- Categorías con muchos valores: frecuencia, codificación por el objetivo con pliegues y CatBoost
- Faltantes que informan: cuándo un valor ausente es una variable
- Redes para tabulares: cuándo vale la pena probarlas
- Problemas resueltos de dificultad creciente y errores típicos: variables que se filtran por el grupo
- Árboles y ensambles a fondo en Aprendizaje automático

**Laboratorios**

- Agregados por grupo: elige la columna de grupo y la función, y mira cuánto mejora la validación
- Importancia de variables: agrega una variable de ruido y mira dónde queda en el ranking

**Prácticas**

- Entrena LightGBM con parámetros por omisión en un concurso tabular de la serie Playground y súbelo. Qué observar: la distancia entre tu validación y la tabla pública.
- Lee la solución ganadora publicada de un concurso tabular de Kaggle. Qué observar: cuántas variables creó a mano y cuántos modelos ensambló.

**La técnica que te llevas:** Línea base de *gradient boosting* en una hora; después, variables por grupo validadas una por una.

### 08. Problemas de pronóstico y series de tiempo

Rezagos, ventanas, validación hacia adelante y pronósticos jerárquicos.

- Cómo reconocerlo: una fecha, un horizonte que pronosticar y muchas series a la vez
- Convertir la serie en tabla: rezagos, ventanas móviles y calendario
- Validación hacia adelante: nunca entrenar con el futuro
- Pronóstico recursivo frente a directo, y el horizonte largo
- Series jerárquicas: tienda, departamento y producto, y la reconciliación
- Problemas resueltos: del pronóstico de ventas a la demanda de energía, como en los concursos M5 y similares
- Errores típicos y simulacro: un rezago que mira una fila de más

**Laboratorios**

- Validación hacia adelante animada: mueve el corte y mira qué datos entrenan y cuáles validan
- Rezagos que se filtran: activa un rezago de horizonte menor que el pronóstico y mira el puntaje falso

**Prácticas**

- Arma en un cuaderno de Kaggle una partición hacia adelante para el concurso de aprendizaje de pronóstico de ventas de tiendas. Qué observar: cómo cambia el error al alejar el horizonte.

**La técnica que te llevas:** Simular en la validación exactamente lo que se sabrá el día del pronóstico.

### 09. Problemas de clases desbalanceadas y eventos raros

Fraude, fallas y enfermedades raras: pocas positivas, métricas engañosas y umbrales.

- Cómo reconocerlo: 1 % de positivos o menos y una métrica como AUC o PR-AUC
- Por qué la exactitud engaña y qué miran AUC y PR-AUC
- Pesos de clase, submuestreo y sobremuestreo: cuándo ayudan y cuándo no
- Pliegues estratificados y la varianza de la validación con pocas positivas
- Problemas resueltos: detección de fraude con transacciones agrupadas por tarjeta
- Errores típicos y simulacro: sobremuestrear antes de partir los datos

**Laboratorios**

- Desbalance en vivo: baja la proporción de positivos y mira cómo se separan exactitud, AUC y PR-AUC
- Varianza de la validación: repite la partición con distintas semillas y mira cuánto se mueve el puntaje

**Prácticas**

- Entrena un modelo en un conjunto público de fraude con tarjetas de Kaggle con y sin pesos de clase. Qué observar: si cambia el AUC, si cambia el umbral óptimo y por qué.

**La técnica que te llevas:** Con pocas positivas, desconfiar de la métrica y de una sola partición: repetir con semillas.

### 10. Problemas de imágenes: clasificar, detectar y segmentar

Modelos preentrenados, aumento de datos, resolución y predicción con aumento.

- Cómo reconocerlo: carpetas de imágenes y una tarea de clase, cajas o máscaras
- La línea base: un modelo preentrenado de `timm` ajustado pocas épocas
- Aumento de datos con Albumentations: cuál ayuda y cuál rompe la etiqueta
- Resolución, tamaño de lote y el presupuesto de GPU del concurso
- Predicción con aumento (*test-time augmentation*) y promedios de pliegues
- Problemas resueltos: clasificación médica, detección de objetos y segmentación con Dice
- Errores típicos y simulacro: la misma persona en entrenamiento y en validación
- Las redes convolucionales y la transferencia de aprendizaje a fondo en Visión por computador y Aprendizaje profundo

**Laboratorios**

- Aumentos en vivo: activa giros, recortes y cambios de color sobre una imagen y mira cuáles conservan la etiqueta
- Dice e IoU: dibuja una máscara sobre la verdad y mira las dos métricas

**Prácticas**

- Ajusta un modelo preentrenado en el concurso de aprendizaje de reconocimiento de dígitos de Kaggle con la GPU gratuita. Qué observar: cuánto mejora la exactitud con aumento de datos y cuánto tarda cada época.

**La técnica que te llevas:** Preentrenado primero, aumentos que respetan la etiqueta y promedio de pliegues al predecir.

### 11. Problemas de texto y modelos de lenguaje

Clasificar, puntuar y extraer de texto con transformers ajustados y modelos de lenguaje.

- Cómo reconocerlo: una columna de texto y una etiqueta, un puntaje o fragmentos que encontrar
- Líneas base rápidas: TF-IDF con un modelo lineal antes del transformer
- Ajustar un transformer preentrenado: longitud máxima, truncado y tasa de aprendizaje
- Concursos con modelos de lenguaje grandes: instrucciones, ajuste con LoRA y evaluación
- Datos externos y datos sintéticos generados con modelos: qué permiten las reglas
- Problemas resueltos: puntuar ensayos con *kappa*, clasificar mensajes y extraer entidades
- Errores típicos y simulacro: truncar justo la parte que tenía la respuesta
- Los transformers por dentro en Modelos de IA

**Laboratorios**

- Tokenizador y truncado: pega un texto, cambia la longitud máxima y mira qué parte ve el modelo
- TF-IDF frente a transformer: compara puntaje y tiempo de entrenamiento en un conjunto pequeño

**Prácticas**

- Sube una línea base de TF-IDF con regresión logística al concurso de aprendizaje de clasificación de mensajes sobre desastres de Kaggle. Qué observar: el puntaje que obtiene una línea base de minutos.

**La técnica que te llevas:** Línea base clásica en minutos, transformer después, y revisar siempre qué parte del texto se trunca.

### 12. Problemas con límites de tiempo, memoria y GPU

Concursos donde el juez corre tu cuaderno: inferencia eficiente y prueba oculta.

- Cómo reconocerlo: la prueba está oculta y el envío es un cuaderno con límite de horas
- El presupuesto de inferencia: cuántos modelos y pliegues caben en el tiempo
- Hacer rápido un modelo: cuantización, menor resolución, menos pliegues y destilación
- Errores que solo aparecen en la prueba oculta: columnas nuevas, tamaños distintos y memoria
- Concursos con API de inferencia: predecir fila por fila en el tiempo
- Problemas resueltos: meter un ensamble de cinco modelos en nueve horas
- Errores típicos y simulacro: el envío que falla a la hora ocho sin dar error útil

**Laboratorios**

- Calculadora de presupuesto: elige modelos, pliegues y resolución, y mira si el cuaderno cabe en el límite
- Juez de juguete con prueba oculta: sube un cuaderno que funciona con los datos públicos y mira qué falla con los ocultos

**Prácticas**

- Lee las reglas de envío de un concurso de código cerrado de Kaggle. Qué observar: el límite de horas, si se permite internet y cómo se cargan los modelos.

**La técnica que te llevas:** Medir el tiempo de inferencia desde el primer día y probar el cuaderno con datos de forma distinta.

## Parte 4 · Los últimos puntos

Cuando el modelo ya es bueno, lo que separa los primeros puestos: ensambles, ajuste fino y posproceso.

### 13. Problemas de combinar modelos: ensambles y *stacking*

Promedios, promedios de rangos, búsqueda voraz de pesos y *stacking* con predicciones fuera de pliegue.

- Por qué un ensamble gana: modelos distintos se equivocan distinto
- Promedio simple, ponderado y de rangos
- Búsqueda voraz de pesos (*hill climbing*) sobre las predicciones fuera de pliegue
- *Stacking*: un segundo modelo con las predicciones del primero, sin fuga
- Diversidad: otras semillas, otras variables, otros tipos de modelo
- Problemas resueltos y errores típicos: el *stacking* que se entrena con predicciones dentro de pliegue
- La base de *bagging* y *stacking* en Aprendizaje automático

**Laboratorios**

- Ensamblador: mueve los pesos de tres modelos y mira la validación; luego deja que la búsqueda voraz los elija
- Correlación entre modelos: elige pares y mira cuánto gana el promedio según lo parecidos que sean

**Prácticas**

- Promedia en un cuaderno de Kaggle las predicciones fuera de pliegue de LightGBM y de una regresión lineal en un concurso Playground. Qué observar: si el promedio supera al mejor modelo solo y cuánto.

**La técnica que te llevas:** Guardar siempre las predicciones fuera de pliegue: son la materia prima de todo ensamble.

### 14. Problemas de ajuste fino, pseudoetiquetas y posproceso

Hiperparámetros con Optuna, promedios de semillas, pseudoetiquetado y reglas que corrigen la salida.

- Cuándo ajustar hiperparámetros y cuándo es tiempo perdido
- Optuna: búsqueda bayesiana con poda de ensayos malos
- Promediar semillas para quitar ruido
- Pseudoetiquetado: usar la prueba sin etiquetas con cuidado
- Posproceso: umbrales por clase, redondeo para *kappa* y restricciones del dominio
- Problemas resueltos y errores típicos: ajustar a la validación hasta sobreajustarla

**Laboratorios**

- Optuna de juguete: mira los ensayos aparecer en la superficie de búsqueda y cómo la poda corta los malos
- Pseudoetiquetas: cambia el umbral de confianza y mira si la validación sube o se contamina

**Prácticas**

- Ajusta con Optuna cinco hiperparámetros de LightGBM en un concurso Playground con 50 ensayos. Qué observar: cuánto mejora frente a los valores por omisión y cuánto cambia entre semillas.

**La técnica que te llevas:** Ajustar solo después de tener buena validación, y medir la mejora contra el ruido de las semillas.

## Parte 5 · El equipo, el tiempo y el entrenamiento

Un concurso dura semanas: cómo se reparte el trabajo, cómo se usa el tiempo y cómo se entrena entre concursos.

### 15. Cómo trabaja un equipo durante el concurso

Reparto del trabajo, pliegues compartidos, fusión de equipos y el plan por semanas.

- Roles en un equipo: datos y variables, modelos, validación y ensamble
- Lo que se comparte desde el día uno: los mismos pliegues, la misma métrica y un formato de predicciones
- Un repositorio, una tabla de experimentos y una reunión corta por semana
- Fusionar equipos: cuándo conviene y cómo se juntan las predicciones
- El plan por semanas: explorar, validar, variar, ensamblar y congelar
- Usar el foro y los cuadernos públicos sin perder tu propia validación
- Errores típicos: cada integrante con sus propios pliegues

**Laboratorios**

- Planificador de concurso: reparte semanas y personas entre tareas y mira qué queda sin hacer al cierre
- Ensamble de equipo: tres integrantes con pliegues iguales o distintos, mira qué pasa al combinar

**Prácticas**

- Lee la publicación de la solución de un equipo ganador en el foro de un concurso cerrado de Kaggle. Qué observar: cómo se repartieron el trabajo y cómo combinaron los modelos de cada integrante.

**La técnica que te llevas:** Pliegues, métrica y formato de predicciones compartidos: el contrato que permite ensamblar el trabajo de todos.

### 16. Entrenamiento semanal y lectura de soluciones ganadoras

Un plan de práctica entre concursos y un método para aprender de los primeros puestos.

- El plan semanal: un problema de cada familia, un repaso de errores y un minisimulacro
- Leer una solución ganadora: validación, variables, modelos, ensamble y lo que no funcionó
- Reproducir una solución con envío tardío y medir cada pieza
- Construir tu biblioteca: funciones de pliegues, métricas, variables y ensambles probadas
- Concursos pasados como banco de práctica: elegir por familia de problema
- Llevar la cuenta: qué familias dominas y cuáles te faltan

**Laboratorios**

- Despiece de una solución: activa y desactiva sus piezas y mira cuánto aporta cada una al puntaje
- Tu mapa de entrenamiento: marca las familias practicadas y mira cuáles quedan en rojo

**Prácticas**

- Elige un concurso cerrado de Kaggle con solución ganadora publicada y reprodúcela parcialmente con envíos tardíos. Qué observar: qué pieza aporta más y cuál apenas se nota.

**La técnica que te llevas:** Aprender de los primeros puestos pieza por pieza y guardar lo que funciona en una biblioteca propia.

### 17. Simulacro completo: un concurso de 48 horas

Un concurso entero contra el reloj, del primer vistazo a los dos envíos finales.

- Las reglas del simulacro: datos nuevos, 48 horas, cinco envíos por día y tabla privada escondida
- Hora 0 a 4: leer, escribir la métrica y elegir la partición
- Hora 4 a 24: línea base, variables y la primera validación confiable
- Hora 24 a 40: variar modelos y guardar predicciones fuera de pliegue
- Hora 40 a 48: ensamblar, congelar y elegir los dos envíos
- La revisión: tabla privada, qué decisión pesó y qué cambiar para el próximo

**Laboratorios**

- Reloj de simulacro con el concurso de juguete del curso: envíos limitados por día y revelación final de la tabla privada
- Bitácora del simulacro: registra cada decisión y compárala con el resultado privado

**Prácticas**

- Haz el simulacro en un concurso de la serie Playground de Kaggle recién abierto, con un límite de 48 horas propias. Qué observar: tu puesto público y privado y en qué hora se fue más tiempo.

**La técnica que te llevas:** Ensayar el concurso completo con reloj: la estrategia de tiempo solo se aprende ejecutándola.
