import numpy as np
from attention import scaled_dot_product_attention 

def rodar_teste_simples():
    print("comeco do teste")

    # 1. Configurando as dimensões do nosso exemplo
    # supondo: 1 (batch), 2 palavras, 
    # 3 números
    tamanho_lote = 1
    tamanho_sequencia = 2
    dimensao = 3 # d_k e d_v

    np.random.seed(42)

    # crianado n° entre 0 e 1
    matriz_Q = np.random.rand(tamanho_lote, tamanho_sequencia, dimensao)
    matriz_K = np.random.rand(tamanho_lote, tamanho_sequencia, dimensao)
    matriz_V = np.random.rand(tamanho_lote, tamanho_sequencia, dimensao)

    print("\n[entrada] matriz Q, K, V:", matriz_Q.shape)

    # iniciando funcao
    saida_final, pesos_atencao = scaled_dot_product_attention(matriz_Q, matriz_K, matriz_V)

    print(f"formato: {pesos_atencao.shape}")
    print(pesos_atencao)

    # a soma de cada linha dos pesos DEVE ser igual a 1
    soma_das_linhas = np.sum(pesos_atencao, axis=-1)
    print(f"soma = 1? \n{soma_das_linhas}")

    print("\n[saida] resposta final:")
    print(f"formato: {saida_final.shape}")
    print(saida_final)
    print("\nteste bem sucedido")

if __name__ == "__main__":
    rodar_teste_simples()