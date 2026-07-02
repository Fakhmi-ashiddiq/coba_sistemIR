from flask import Flask, render_template, request
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

app = Flask(__name__)

# ===============================
# PATH DATASET
# ===============================
DATASET_STEMMED = 'dataset_stemmed'   # untuk IR
DATASET_RAW = 'dataset'               # untuk ringkasan

# ===============================
# LOAD DOKUMEN STEMMED
# ===============================
filenames = []
documents_stemmed = []

for file in os.listdir(DATASET_STEMMED):
    if file.endswith('.txt'):
        filenames.append(file)
        with open(os.path.join(DATASET_STEMMED, file), 'r', encoding='utf-8') as f:
            documents_stemmed.append(f.read())

# ===============================
# TF-IDF (AMAN UNTUK ESPORT & INDONESIA)
# ===============================
vectorizer = TfidfVectorizer(
    token_pattern=r'(?u)\b\w+\b',
    lowercase=True
)

tfidf_matrix = vectorizer.fit_transform(documents_stemmed)

# ===============================
# INVERTED INDEX (FITUR 2)
# ===============================
inverted_index = {}

for idx, content in enumerate(documents_stemmed):
    words = set(content.split())
    for word in words:
        if word not in inverted_index:
            inverted_index[word] = []
        inverted_index[word].append(filenames[idx])

# ===============================
# STEMMER QUERY (SASTRAWI)
# ===============================
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# ===============================
# ROUTE UTAMA
# ===============================
@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    query = ''

    if request.method == 'POST':
        query = request.form['query'].lower()
        query_stemmed = stemmer.stem(query)

        # Vector query
        query_vec = vectorizer.transform([query_stemmed])
        similarity = cosine_similarity(query_vec, tfidf_matrix)[0]

        ranked_docs = sorted(
            zip(filenames, similarity),
            key=lambda x: x[1],
            reverse=True
        )

        for doc, score in ranked_docs:
            if score > 0:
                # ===============================
                # LOAD DOKUMEN ASLI (RAW)
                # ===============================
                raw_path = os.path.join(DATASET_RAW, doc)
                if not os.path.exists(raw_path):
                    continue

                with open(raw_path, 'r', encoding='utf-8') as f:
                    raw_content = f.read()

                # ===============================
                # EXTRACTIVE SUMMARIZATION (FITUR 6)
                # ===============================
                sentences = [s.strip() for s in raw_content.split('.') if len(s.strip()) > 20]
                sentence_scores = {}

                for sent in sentences:
                    sent_vec = vectorizer.transform(
                        [stemmer.stem(sent.lower())]
                    )
                    sentence_scores[sent] = cosine_similarity(sent_vec, query_vec)[0][0]

                top_sentences = sorted(
                    sentence_scores,
                    key=sentence_scores.get,
                    reverse=True
                )[:2]

                snippet = '. '.join(top_sentences) + '...'

                # fallback
                if len(snippet) < 50:
                    snippet = raw_content[:200].replace('\n', ' ') + '...'

                title = doc.replace('.txt', '').replace('_', ' ')

                results.append({
                    'title': title,
                    'score': round(score, 3),
                    'snippet': snippet
                })

    return render_template('index.html', results=results, query=query)


if __name__ == '__main__':
    app.run(debug=True)
