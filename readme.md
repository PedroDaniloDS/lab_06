# laboratório 6: tokenizador bpe e wordpiece

## sobre os tokens do wordpiece
o sinal de cerquilha (##) nos tokens resultantes (como em ##mente) indica que aquele fragmento não é o começo de uma palavra, mas sim a continuação da palavra anterior que foi quebrada. 

o uso de sub-palavras é fundamental para evitar que o modelo trave diante de um vocabulário desconhecido (out-of-vocabulary). se o modelo esbarra em uma palavra que nunca viu, ele não falha; em vez disso, ele quebra essa palavra inédita em pedaços menores (radicais, prefixos ou sufixos) que já existem no seu dicionário.

## uso de inteligência artificial
na construção da lógica de substituição de strings na função `merge_vocab` (2). a ia ajudou a montar a expressão regular (`re.compile`) para garantir que apenas os pares exatos isolados por espaços fossem fundidos, evitando bugs na concatenação. o código foi revisado e testado por mim.