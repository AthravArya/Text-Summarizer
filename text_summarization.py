"""Text Summarization Using NLP - TF-IDF based extractive summarizer."""

import math
import re
from collections import Counter

# Standard English stopwords (same as NLTK's English stopwords list)
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an",
    "and", "any", "are", "aren", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can", "couldn",
    "couldn't", "d", "did", "didn", "didn't", "do", "does", "doesn", "doesn't",
    "doing", "don", "don't", "down", "during", "each", "few", "for", "from",
    "further", "had", "hadn", "hadn't", "has", "hasn", "hasn't", "have", "haven",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "i'd", "i'll", "i'm", "i've",
    "if", "in", "into", "is", "isn", "isn't", "it", "it'd", "it'll", "it's", "its",
    "itself", "just", "ll", "m", "ma", "me", "mightn", "mightn't", "more", "most",
    "mustn", "mustn't", "my", "myself", "needn", "needn't", "no", "nor", "not",
    "now", "o", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "re", "s", "same", "shan", "shan't", "she",
    "she'd", "she'll", "she's", "should", "should've", "shouldn", "shouldn't",
    "so", "some", "such", "t", "than", "that", "that'll", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under", "until",
    "up", "ve", "very", "was", "wasn", "wasn't", "we", "we'd", "we'll", "we're",
    "we've", "were", "weren", "weren't", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "won", "won't", "wouldn", "wouldn't",
    "y", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves",
}


def tokenize_sentences(text):
    """Split the text into a list of sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def remove_stopwords(sentence):
    """Lowercase a sentence, split it into words, and drop stopwords and punctuation."""
    words = re.findall(r"[a-zA-Z]+", sentence.lower())
    return [word for word in words if word not in STOP_WORDS]


def calculate_tfidf(sentences):
    """Return one {word: tfidf} dictionary per sentence (each sentence = one document)."""
    cleaned = [remove_stopwords(sentence) for sentence in sentences]
    total = len(sentences)

    # Document frequency: number of sentences that contain each word
    doc_freq = Counter()
    for words in cleaned:
        doc_freq.update(set(words))

    tfidf = []
    for words in cleaned:
        scores = {}
        for word, count in Counter(words).items():
            tf = count / len(words)                    # term frequency
            idf = math.log(total / doc_freq[word]) + 1  # inverse document frequency
            scores[word] = tf * idf
        tfidf.append(scores)
    return tfidf


def score_sentences(tfidf):
    """A sentence's score is the sum of the TF-IDF values of its words."""
    return [sum(word_scores.values()) for word_scores in tfidf]


def generate_summary(sentences, scores, num_sentences):
    """Pick the top-scoring sentences and return them in their original order."""
    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    top_positions = sorted(ranked[:num_sentences])  # sort positions = original order
    return " ".join(sentences[i] for i in top_positions)


def summarize_text(text, num_sentences=3):
    """Main function: return a summary of `text` with `num_sentences` sentences."""
    if not text or not text.strip():
        return ""

    num_sentences = max(1, num_sentences)
    sentences = tokenize_sentences(text)

    # Text is already short enough, so return it as it is
    if len(sentences) <= num_sentences:
        return text.strip()

    tfidf = calculate_tfidf(sentences)
    scores = score_sentences(tfidf)
    return generate_summary(sentences, scores, num_sentences)


if __name__ == "__main__":
    sample = (
        "Artificial intelligence is the simulation of human intelligence by machines. "
        "Natural language processing helps computers understand human language. "
        "Text summarization is an important task in natural language processing. "
        "It reduces a long document into a short version that keeps the key information. "
        "Extractive summarization selects the most important sentences from the text. "
        "The TF-IDF technique gives higher scores to words that are frequent in one "
        "sentence but rare in the rest of the document. "
        "Summaries save time and help readers grasp information quickly."
    )

    summary = summarize_text(sample, num_sentences=3)

    print("Original text:\n", sample)
    print("\nSummary:\n", summary)
    print("\nOriginal sentences:", len(tokenize_sentences(sample)))
    print("Summary sentences:", len(tokenize_sentences(summary)))
