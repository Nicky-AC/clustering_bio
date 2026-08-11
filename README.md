# Segmentación Biométrica mediante Algoritmos de Agrupamiento (Clustering)

Proyecto académico de la asignatura **Aprendizaje Automático**, enfocado en comparar distintos algoritmos de clustering para segmentar una población según variables biométricas mixtas (numéricas y categóricas), sin usar la etiqueta real durante el entrenamiento.

## Objetivo

Comparar el desempeño de **K-Means**, **K-Medoids**, **K-Modas** y **K-Prototypes** para agrupar personas según su perfil biométrico, evaluando cuál algoritmo captura mejor los patrones reales de clasificación de peso corporal (`Nivel`: Bajo, Normal, Sobrepeso, Obesidad), sin usar esa columna como variable de entrenamiento.

## Dataset

- **4,800 registros**, 7 columnas.
- **Variables numéricas**: Edad, Altura, Peso.
- **Variables categóricas**: Etapa (Niño / Adulto / Anciano), Sexo (M / F).
- **Variable objetivo (excluida del entrenamiento)**: Nivel de peso corporal, usada únicamente para validar los resultados.
- La variable IMC se excluyó del entrenamiento por ser derivada de Peso y Altura, evitando redundancia.

## Metodología

1. **Análisis exploratorio de datos (EDA)** de las variables numéricas y categóricas.
2. **Preprocesamiento**: estandarización de variables numéricas y codificación de categóricas según el algoritmo.
3. **Entrenamiento comparativo** de 4 algoritmos:
   - **K-Means**: solo variables numéricas.
   - **K-Medoids**: con distancia de Gower, para manejar mejor outliers.
   - **K-Modas**: solo variables categóricas.
   - **K-Prototypes**: variables numéricas y categóricas de forma nativa, sin necesidad de encoding artificial.
4. **Evaluación de resultados** con métricas de validación interna y externa:
   - Silhouette Score
   - Índice de Davies-Bouldin
   - Pureza de clusters (contraste contra el `Nivel` real)
   - V-measure

## Resultados principales

- **K-Prototypes** obtuvo el mejor desempeño general: al tratar variables numéricas y categóricas de forma nativa, produjo los clusters con mayor coherencia biológica.
- **K-Medoids** (con distancia de Gower) resultó ser la alternativa más robusta frente a outliers, relevante en datasets de salud donde pueden existir mediciones atípicas.
- **K-Means** sigue siendo útil cuando solo se dispone de variables numéricas, pero pierde capacidad explicativa al no incorporar directamente las variables categóricas.
- **K-Modas** aportó poco valor en este caso particular, dado que solo había 2 variables categóricas, insuficientes para caracterizar el riesgo de salud sin las numéricas.

## Aplicación práctica

En contextos de salud preventiva, este tipo de modelos de clustering permite identificar perfiles de riesgo (por ejemplo, niños con bajo peso o personas mayores con obesidad) sin necesidad de un diagnóstico previo, facilitando intervenciones tempranas en poblaciones vulnerables.

## Herramientas utilizadas

- **Python**: pandas, NumPy, Matplotlib
- **scikit-learn**: KMeans, StandardScaler, métricas de evaluación
- **scikit-learn-extra**: KMedoids
- **kmodes**: KModes, KPrototypes
- **gower**: cálculo de distancia de Gower para datos mixtos

## Cómo ejecutar

```bash
pip install kmodes scikit-learn-extra gower pandas numpy matplotlib
jupyter notebook clustering_biometrico_fixed.ipynb
```

## Autora

Sharon Nicole Acosta Caraballo — Estudiante de Matemáticas, Universidad de Cartagena
