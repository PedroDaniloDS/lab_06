import re
from collections import defaultdict
from transformers import AutoTokenizer

vocab = {
    'l o w </w>': 5,
    'l o w e r </w>': 2,
    'n e w e s t </w>': 6,
    'w i d e s t </w>': 3
}

#1: pegar frequencias dos pares
def get_stats(vocab):
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[tuple(symbols[i:i+2])] += freq
    return pairs

#2: fundir o par mais frequente
def merge_vocab(pair, v_in):
    v_out = {}
    bigram = re.escape(' '.join(pair))
    p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
    for word in v_in:
        w_out = p.sub(''.join(pair), word)
        v_out[w_out] = v_in[word]
    return v_out

print("--- iniciando treinamento bpe ---")
for i in range(5):
    pairs = get_stats(vocab)
    if not pairs:
        break
    best = max(pairs, key=pairs.get)
    vocab = merge_vocab(best, vocab)
    
    print(f"iteracao {i+1} | par fundido: {best}")
    print(f"vocabulario: {vocab}\n")

# 3: wordpiece com hugging face
print("--- testando wordpiece (bert) ---")
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

frase = "os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."
tokens = tokenizer.tokenize(frase)

print("tokens gerados:")
print(tokens)