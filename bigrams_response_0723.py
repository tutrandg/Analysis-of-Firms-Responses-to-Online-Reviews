import pandas as pd
import re
from collections import Counter
from itertools import tee

# 0) Contraction map — add any others you need
CONTRACTIONS = {
   "don't": "do not","doesn't": "does not","didn't": "did not","can't": "cannot",
    "couldn't": "could not","won't": "will not","wouldn't": "would not","isn't": "is not",
    "aren't": "are not","wasn't": "was not","weren't": "were not","haven't": "have not",
    "hasn't": "has not","hadn't": "had not","shouldn't": "should not","mightn't": "might not",
    "mustn't": "must not","i'm": "i am","you're": "you are","he's": "he is","she's": "she is",
    "it's": "it is","we're": "we are","they're": "they are","i've": "i have","we've": "we have",
    "they've": "they have","i'll": "i will","you'll": "you will","he'll": "he will","she'll": "she will",
    "we'll": "we will","they'll": "they will","i'd": "i would","you'd": "you would","he'd": "he would",
    "she'd": "she would","we'd": "we would","they'd": "they would"
    # …etc…
}

def expand_contractions(text: str) -> str:
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(k) for k in CONTRACTIONS) + r')\b'
    )
    return pattern.sub(lambda m: CONTRACTIONS[m.group(0)], text)

def clean_text(text: str) -> str:
    text = text.lower()
    text = expand_contractions(text)
    text = re.sub(r'[^a-z\s]', ' ', text)   # keep only letters+spaces 
    return re.sub(r'\s+', ' ', text).strip()

def remove_stop_words(tokens: list[str], stop_words: set[str]) -> list[str]:
    return [tok for tok in tokens if tok not in stop_words]

def generate_bigrams(tokens: list[str]):
    a, b = tee(tokens)
    next(b, None)
    return zip(a, b)

def compute_bigrams_from_replies(df: pd.DataFrame, stop_words: set[str]) -> Counter:
    ctr = Counter()
    for owner_list in df.get("owner_replies", pd.Series([])):
        # each cell is a list of dicts
        for reply in owner_list or []:
            txt = reply.get("comment", "")
            toks = clean_text(txt).split()
            toks = remove_stop_words(toks, stop_words)
            ctr.update(generate_bigrams(toks))
    return ctr

def process_json(
    input_file: str,
    output_bigrams: str,
    stop_words: set[str]
):
    # 1) load the merged array
    df = pd.read_json(input_file)  # expects a top-level JSON list

    # 2) compute bigram counts
    bigram_counts = compute_bigrams_from_replies(df, stop_words)

    # 3) build a DataFrame sorted by descending freq
    bigram_df = (
        pd.DataFrame(
            [
                {"Bigram": [w1, w2], "Frequency": freq}
                for (w1, w2), freq in bigram_counts.most_common()
            ]
        )
    )

    # 4) write JSON-Lines: one {"Bigram":[w1,w2],"Frequency":n} per line
    bigram_df.to_json(
        output_bigrams,
        orient="records",
        lines=True,
        force_ascii=False
    )

    print(f"✔ Saved {len(bigram_df)} bigrams to '{output_bigrams}' (JSON-Lines)")

if __name__ == "__main__":
    # minimal stop-word set; extend as needed
    stop_words = {
    # Core stop-words
        "i","me","my","mine","we","us","our","ours","you","your","yours",
        "he","him","his","she","her","hers","it","its","they","them","their",
        "what","which","this","that","am","is","are","was","were","be","been",
        "being","have","has","had","do","does","did","a","an","the","and","but",
        "if","or","because","as","until","while","of","at","by","for","with",
        "about","between","into","through","during","before","after","to","from",
        "up","down","in","out","on","off","over","under","again","then","once",
        "here","there","when","where","why","how","all","any","both","each","few",
        "more","most","other","some","such","no","nor","not","only","own","same",
        "so","than","too","very","just","now","also","even","really","still","yet",
        "always","never","perhaps","maybe","much","many","could","would","should",
        "might","must","cannot","don't","doesn't","didn't","haven't","hasn't","won't",
        "can't","will","within","along","shall","th",
        # Extras
        "also","even","really","still","yet","always","never","perhaps",
        "maybe","much","many","could","would","should","might","must",
        "don't","doesn't","didn't","haven't","hasn't","won't","besides",
        "first","second","third","next","can","ever","every",
        # Domain-specific
        "hotel","hotels","room","rooms","stay","night","nights","checkin",
        "checkout","service","services","staff"
    }

    # also drop the apostrophe-less forms
    stop_words.update(k.replace("'", "") for k in CONTRACTIONS.keys())

    process_json(
        input_file="yelp_owner_replies_merged.json",
        output_bigrams="bigram_response_0723.json",
        stop_words=stop_words
    )
