"""Text Summarization Using NLP - TF-IDF based extractive summarizer."""

import math
import os
from collections import Counter

import nltk

# Vercel pe sirf /tmp writable hota hai
nltk_data_dir = "/tmp/nltk_data"
os.makedirs(nltk_data_dir, exist_ok=True)
if nltk_data_dir not in nltk.data.path:
    nltk.data.path.append(nltk_data_dir)

# Download required NLTK data to /tmp (skipped if already present)
for package in ["punkt", "punkt_tab", "stopwords"]:
    resource_path = f"corpora/{package}" if package == "stopwords" else f"tokenizers/{package}"
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(package, download_dir=nltk_data_dir, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

stop_words = set(stopwords.words("english"))


def tokenize_sentences(text):
    """Split the text into a list of sentences."""
    return sent_tokenize(text)


def remove_stopwords(sentence):
    """Lowercase a sentence, split it into words, and drop stopwords and punctuation."""
    words = word_tokenize(sentence.lower())
    # isalpha() keeps only real words (removes punctuation and numbers)
    return [word for word in words if word.isalpha() and word not in stop_words]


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
