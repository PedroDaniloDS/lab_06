import numpy as np

def applying_softmax_row_matrix(x): # 
    """
    faço a aplicação da funcao softmax em cada linha da matriz
    a logica de subtrair o valor da linha é para garantir um valor numerico estavel
    """
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

def scaled_dot_product_attention(Q, K, V):

    # acha a dm das chaves d_k obtendo k
    d_k = K.shape[-1]
    
    # criação do batch_size, aplicando scaling, aplicando softmax em cada linha e multplicando a matroz
    scores = np.matmul(Q, K.swapaxes(-1, -2))
    scaled_scores = scores / np.sqrt(d_k)
    attention_weights = applying_softmax_row_matrix(scaled_scores)
    output = np.matmul(attention_weights, V)

    return output, attention_weights



if __name__ == "__main__":
    np.random.seed(42)
    batch_size = 1
    seq_length = 3
    d_model = 4

    Q = np.random.rand(batch_size, seq_length, d_model)
    K = np.random.rand(batch_size, seq_length, d_model)
    V = np.random.rand(batch_size, seq_length, d_model)

    output, attention_weights = scaled_dot_product_attention(Q, K, V)

    print("peso:")
    print(attention_weights)

    print("\nmec. atenção:")
    print(output)