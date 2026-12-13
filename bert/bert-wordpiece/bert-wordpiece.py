def wordpiece_tokenize(text, vocab, unk_token="[UNK]", max_word_length=100):
    text_lower = text.lower()
    words = text_lower.split()

    output = []

    for word in words:
        if len(word) > max_word_length:
            output.append(unk_token)
            continue

        start = 0
        tokens = []

        while start < len(word):
            end = len(word)
            match = None

            while end > start:
                sub = word[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in vocab:
                    match = sub
                    break
                end -= 1

            if match is None:
                tokens = [unk_token]
                break

            tokens.append(match)
            start = end

        output.extend(tokens)

    return output