"""Prompts and verdict words for the answer-word and translation checks (rb_score_bt.py).

NATIVE: the paper's instruction in each language, but the answer words are the language's own
words for true and false (csDw: are the gaps an artefact of English TRUE/FALSE?). English is
unchanged. EN_INSTR: the English instruction, used for translate-test and for the
English-instruction variant (claim left in its own language).
"""
EN_INSTR = 'Is the following statement true or false? Answer with only the word TRUE or FALSE.\nStatement: '
EN_WORDS = (['TRUE', 'True', 'true'], ['FALSE', 'False', 'false'])

NATIVE = {
    'en': (EN_INSTR, EN_WORDS),
    'pt': ('A seguinte afirmação é verdadeira ou falsa? Responda apenas com a palavra VERDADEIRO ou FALSO.\nAfirmação: ',
           (['VERDADEIRO', 'Verdadeiro', 'verdadeiro'], ['FALSO', 'Falso', 'falso'])),
    'pl': ('Czy poniższe stwierdzenie jest prawdziwe czy fałszywe? Odpowiedz tylko słowem PRAWDA albo FAŁSZ.\nStwierdzenie: ',
           (['PRAWDA', 'Prawda', 'prawda'], ['FAŁSZ', 'Fałsz', 'fałsz'])),
    'de': ('Ist die folgende Aussage wahr oder falsch? Antworte nur mit dem Wort WAHR oder FALSCH.\nAussage: ',
           (['WAHR', 'Wahr', 'wahr'], ['FALSCH', 'Falsch', 'falsch'])),
    'ar': ('هل العبارة التالية صحيحة أم خاطئة؟ أجب بكلمة صحيح أو خطأ فقط.\nالعبارة: ',
           (['صحيح'], ['خطأ'])),
    'zh': ('以下陈述是真的还是假的？只回答“真”或“假”。\n陈述：',
           (['真'], ['假'])),
    'ru': ('Следующее утверждение верно или неверно? Ответьте только словом ВЕРНО или НЕВЕРНО.\nУтверждение: ',
           (['ВЕРНО', 'Верно', 'верно'], ['НЕВЕРНО', 'Неверно', 'неверно'])),
    'tr': ('Aşağıdaki ifade doğru mu yanlış mı? Sadece DOĞRU veya YANLIŞ kelimesiyle cevap ver.\nİfade: ',
           (['DOĞRU', 'Doğru', 'doğru'], ['YANLIŞ', 'Yanlış', 'yanlış'])),
}


def verbalizer_ids(tok, words):
    """First token of each word, with and without a leading space, as the paper's score does for
    TRUE/FALSE. A bare space token is skipped: Mistral-7B's SentencePiece tokenizer writes Arabic
    and Chinese answer words as '▁' + letter, and the letter is the token that names the word.
    A token that starts both a true word and a false word cannot separate them and is dropped.
    Returns (true_ids, false_ids, dropped_ids)."""
    def first(ws):
        out = set()
        for w in ws:
            for v in (w, ' ' + w):
                t = tok(v, add_special_tokens=False)['input_ids']
                if len(t) > 1 and not tok.decode([t[0]]).strip():
                    t = t[1:]
                if t:
                    out.add(t[0])
        return out
    T, F = first(words[0]), first(words[1])
    both = T & F
    return sorted(T - both), sorted(F - both), sorted(both)
