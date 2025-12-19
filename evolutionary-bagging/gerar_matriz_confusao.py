import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from data_processing import load_data
from evobagging_methods import EvoBagging
import numpy as np
import multiprocessing

# --- PROTEÇÃO OBRIGATÓRIA PARA MAC OS ---
if __name__ == "__main__":
    multiprocessing.freeze_support()

    # Configuração
    dataset_name = 'alzheimer'
    print(f"--- Gerando Matriz de Confusão para {dataset_name} ---")

    # 1. Carregar Dados
    X_train, X_test, y_train, y_test = load_data(dataset_name, test_size=0.2)
    
    # Inicializar EvoBagging (procs=1 para evitar overhead, mas seguro agora)
    opt = EvoBagging(
        X_train, y_train, n_select=0, n_new_bags=15, 
        max_initial_size=int(X_train.shape[0]), 
        n_crossover=50, n_mutation=8, mutation_size=int(X_train.shape[0]*0.05), 
        size_coef=10000, metric='accuracy', procs=1
    )

    # Gerar População Final (Simulada rápida)
    print("Inicializando população...")
    bags = {i: opt.gen_new_bag() for i in range(100)}
    bags = opt.evaluate_bags(bags)
    
    # Evoluir algumas gerações para refinar
    print("Refinando modelos...")
    for i in range(10): 
        bags = opt.evobagging_optimization(bags)

    # 2. Fazer Predição Final
    print("Calculando matriz de confusão...")
    preds_list = np.array([bag['clf'].predict(X_test) for bag in bags.values()])
    
    # Votação Majoritária
    final_preds = (np.mean(preds_list, axis=0) >= 0.5).astype(int)

    # 3. Plotar Matriz
    cm = confusion_matrix(y_test, final_preds)
    
    plt.figure(figsize=(6, 5))
    # Mapa de calor azul (clássico para artigos)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 16})
    plt.xlabel('Classe Predita (Modelo)')
    plt.ylabel('Classe Real (Dados)')
    plt.title(f'Matriz de Confusão: EvoBagging no Alzheimer')
    plt.tight_layout()
    
    output_path = 'images/alzheimer_confusion_matrix.png'
    plt.savefig(output_path, dpi=300)
    print(f"✅ Sucesso! Matriz salva em: {output_path}")