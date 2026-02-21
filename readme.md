# Implementação de Self-Attention (Scaled Dot-Product)

Este projeto traz a implementação do mecanismo de atenção (Scaled Dot-Product Attention) feito do zero. O objetivo é mostrar a matemática e a lógica por trás da transformação das matrizes Query (Q), Key (K) e Value (V), usando apenas operações de álgebra linear com o NumPy, sem depender de camadas prontas de bibliotecas de Deep Learning.

## Como testar o código

[cite_start]O processo para rodar a validação é bem direto[cite: 18]:

1. Tenha o Python e a biblioteca NumPy instalados na sua máquina.
2. Baixe ou clone este repositório.
3. Abra o terminal na pasta do projeto e rode o script de teste:
   `python test_attention.py`

O terminal vai exibir os pesos de atenção calculados (a matriz de probabilidades) e o resultado final da operação.

## Por que dividimos por $\sqrt{d_k}$?

[cite_start]A fórmula clássica do mecanismo divide o produto escalar de Q e K pela raiz quadrada da dimensão das chaves ($\sqrt{d_k}$)[cite: 19]. Mas qual é a lógica prática disso?

Imagine que as dimensões das suas matrizes sejam muito grandes. Quando você faz a multiplicação entre Query e Key, os valores resultantes podem crescer absurdamente. O problema é que, logo na sequência, nós passamos esses números pela função Softmax. Se o Softmax recebe números gigantes, ele tende a jogar a probabilidade do maior número para quase 100% e o resto para zero. Isso faz com que os gradientes fiquem minúsculos e a rede neural simplesmente pare de aprender.

Dividir pela raiz quadrada de $d_k$ funciona como um freio. Ele reduz a escala desses números de volta para um patamar seguro, garantindo que o Softmax entregue uma distribuição mais suave e o modelo continue aprendendo de forma eficiente.

## O que entra e o que sai (Exemplo Prático)

[cite_start]Para provar que a lógica faz sentido, criei um cenário básico no script de teste[cite: 20]:

* **A Entrada (Input):** Simulamos um lote contendo 1 sequência com 3 elementos, onde cada elemento é representado por um vetor de tamanho 4. Então, nossas matrizes iniciais Q, K e V têm o formato `(1, 3, 4)`.
* **O Processamento:** O código calcula os pesos de atenção gerando uma matriz `(1, 3, 3)`. Essa matriz diz basicamente o quanto cada um dos 3 elementos da sequência deve "prestar atenção" nos outros. A soma de cada linha dessa matriz é sempre 1.
* **A Saída (Output):** O resultado final, após cruzar os pesos com a matriz V, devolve um formato idêntico ao da entrada: `(1, 3, 4)`. A informação foi processada e ganhou contexto, mas a estrutura dos dados se manteve intacta para seguir para a próxima camada da rede.