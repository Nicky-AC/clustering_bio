import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, v_measure_score
from sklearn.metrics.cluster import contingency_matrix
import gower
import permetrics.clustering as pm_clust
import pickle
import warnings

# Desactivar advertencias innecesarias para una consola limpia
warnings.filterwarnings('ignore')

def calculate_purity(y_true, y_pred):
    matrix = contingency_matrix(y_true, y_pred)
    return np.sum(np.amax(matrix, axis=0)) / np.sum(matrix)

# 1. Carga y preparación
df_full = pd.read_csv('EdadPesoAlturaCategoriasUnificadas.csv', index_col=0)

# Limpieza básica: asegurar que no haya NaNs que rompan K-Prototypes
df_full = df_full.dropna()

y_true = df_full['Nivel'].astype('category').cat.codes.values
datos_clustering = df_full.drop(['Nivel', 'IMC'], axis=1)

cat_cols = ['Etapa', 'Sexo']
num_cols = ['Edad', 'Altura', 'Peso']
cat_idx = [datos_clustering.columns.get_loc(col) for col in cat_cols]

# Escalado y Jitter para robustez numérica
scaler = StandardScaler()
df_scaled = datos_clustering.copy()
df_scaled[num_cols] = scaler.fit_transform(datos_clustering[num_cols])

# AÑADIR JITTER: Evita que el algoritmo colapse por valores idénticos en K altos
df_scaled[num_cols] += np.random.normal(0, 1e-6, df_scaled[num_cols].shape)

print("Calculando matriz de Gower...")
dist_matrix = gower.gower_matrix(datos_clustering)
dist_matrix = np.clip(dist_matrix, 0, 1) # Asegurar estabilidad numérica

# 2. Bucle de evaluación robusto
k_range = range(2, 23) # Ajustado para probar el rango completo
res = {'k': [], 'sil': [], 'db': [], 'purity': [], 'fmi': []}

for k in k_range:
    try:
        print(f"Procesando K={k}...", end="\r")
        
        # n_init alto y n_jobs=1 para evitar errores de hilos en Python 3.14
        kp = KPrototypes(n_clusters=k, init='random', n_init=15, n_jobs=1, verbose=0)
        clusters = kp.fit_predict(df_scaled.values, categorical=cat_idx)
        
        # Verificación: si kp no converge o falla internamente
        if clusters is None: continue

        # Métricas
        sil = silhouette_score(dist_matrix, clusters, metric="precomputed")
        db = davies_bouldin_score(df_scaled[num_cols], clusters)
        
        evaluator = pm_clust.ClusteringMetric(y_true, clusters)
        try:
            pur = evaluator.purity()
            fmi = evaluator.fowlkes_mallows_index()
            # Si devuelven diccionarios (depende de la versión), extraemos el valor
            if isinstance(pur, dict): pur = list(pur.values())[0]
            if isinstance(fmi, dict): fmi = list(fmi.values())[0]
        except:
            pur = calculate_purity(y_true, clusters)
            fmi = v_measure_score(y_true, clusters)
        
        res['k'].append(k)
        res['sil'].append(sil)
        res['db'].append(db)
        res['purity'].append(pur)
        res['fmi'].append(fmi)

    except ValueError as e:
        print(f"\n[Error] K={k} no pudo inicializar: {e}. Continuando...")
        continue
    except Exception as e:
        print(f"\n[Error inesperado] K={k}: {e}")
        continue

print("\nEvaluación finalizada.")

# 3. Gráficas (Solo si hay datos para graficar)
if len(res['k']) > 0:
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Análisis de Clustering Robusto', fontsize=16)

    axs[0, 0].plot(res['k'], res['sil'], 'o-', color='navy')
    axs[0, 0].set_title('Silhouette Score (Gower)')

    axs[0, 1].plot(res['k'], res['db'], 'o-', color='darkred')
    axs[0, 1].set_title('Davies-Bouldin Index')

    axs[1, 0].plot(res['k'], res['purity'], 'o-', color='darkgreen')
    axs[1, 0].set_title('Purity Score')

    axs[1, 1].plot(res['k'], res['fmi'], 'o-', color='darkorange')
    axs[1, 1].set_title('Fowlkes-Mallows / V-Measure')

    for ax in axs.flat:
        ax.set_xlabel('K')
        ax.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # Guardar resultados
    with open('resultados_clustering.pickle', 'wb') as f:
        pickle.dump(res, f)
    print("Resultados guardados en 'resultados_clustering.pickle'")
else:
    print("No se pudieron generar resultados.")