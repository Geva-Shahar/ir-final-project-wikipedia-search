import os
import re
import sys
from collections import Counter
from math import log, log10
from pathlib import Path
from functools import lru_cache

import numpy as np
from flask import Flask, request, jsonify
from nltk.corpus import stopwords

from indexing import inverted_index_gcp
from indexing.doc_data import DocData
from indexing.inverted_index_gcp import InvertedIndex

# Use the original module name for loading pickle files
sys.modules["inverted_index_gcp"] = inverted_index_gcp

BUCKET_NAME = "342728409"
N = 6348910

DATA_DIR = Path(os.environ.get("IR_DATA_DIR", Path.home() / "ir_data"))

BODY_DIR = "postings_gcp"
TITLE_DIR = "title_index"
ANCHOR_DIR = "anchor_index"

# Stopwords used in the indexing process
english_stopwords = frozenset(stopwords.words('english'))

corpus_stopwords = [
    "category", "references", "also", "external", "links",
    "may", "first", "see", "history", "people", "one", "two",
    "part", "thumb", "including", "second", "following",
    "many", "however", "would", "became"
]

all_stopwords = english_stopwords.union(corpus_stopwords)

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)


def tokenize(text):
    if not text:
        return []

    tokens = [token.group() for token in RE_WORD.finditer(text.lower())]
    tokens = [token for token in tokens if token not in all_stopwords]
    return tokens


@lru_cache(maxsize=1)
def load_data():
    # Load the three indexes
    body_index = InvertedIndex.read_index(DATA_DIR / BODY_DIR, "body_index")
    title_index = InvertedIndex.read_index(DATA_DIR / TITLE_DIR, "index")
    anchor_index = InvertedIndex.read_index(DATA_DIR / ANCHOR_DIR, "index")

    # Load document information
    docs = DocData.load(DATA_DIR / "doc_data")

    return body_index, title_index, anchor_index, docs


@lru_cache(maxsize=1)
def get_avg_doc_length():
    _, _, _, docs = load_data()
    return float(docs.lengths(docs.ids).mean())


def get_query_weights(query, index):
    tokens = tokenize(query)
    query_counts = Counter(tokens)
    weights = {}

    for term, tf in query_counts.items():
        df = index.df.get(term, 0)

        if df == 0:
            continue

        idf = log10(N / df)
        weights[term] = tf * idf

    return weights


def rank_body(query, index, docs, top_n=100):
    if top_n <= 0:
        return []

    query_weights = get_query_weights(query, index)

    if not query_weights:
        return []

    scores = np.zeros(len(docs))

    # Calculate the dot product
    for term, weight in query_weights.items():
        idf = log10(N / index.df[term])

        doc_ids, tfs = index.read_posting_arrays(
            DATA_DIR / BODY_DIR, term
        )

        rows, found = docs.find(doc_ids)
        scores[rows[found]] += weight * tfs[found] * idf

    # Normalize matching documents
    query_norm = np.linalg.norm(list(query_weights.values()))

    if query_norm == 0:
        return []

    candidates = np.flatnonzero(scores > 0)
    norms = docs.norms(docs.ids[candidates])

    valid = norms > 0
    candidates = candidates[valid]

    scores[candidates] /= norms[valid] * query_norm

    # Get the top matching documents
    ranked = candidates[np.lexsort((docs.ids[candidates], -scores[candidates]))][:top_n]

    return docs.results(docs.ids[ranked])


def rank_binary(query, index, docs, folder):
    tokens = set(tokenize(query))
    scores = Counter()

    # Count distinct matching query terms
    for term in tokens:
        if term not in index.df:
            continue

        doc_ids, _ = index.read_posting_arrays(
            DATA_DIR / folder, term
        )

        scores.update(doc_ids)

    # Sort by the number of matching terms
    ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))

    return docs.results(ranked)


def rank_bm25(query, index, docs, top_n=100, k1=1.5, b=0.25):
    tokens = set(tokenize(query))

    if not tokens or top_n <= 0:
        return []

    avgdl = get_avg_doc_length()
    scores = np.zeros(len(docs))

    if avgdl == 0:
        return []

    for term in tokens:
        df = index.df.get(term, 0)

        if df == 0:
            continue

        idf = log(1 + (N - df + 0.5) / (df + 0.5))

        doc_ids, tfs = index.read_posting_arrays(
            DATA_DIR / BODY_DIR, term
        )

        rows, found = docs.find(doc_ids)
        lengths = docs.lengths(doc_ids[found])
        tfs = tfs[found]

        # Calculate BM25 scores
        numerator = tfs * (k1 + 1)
        denominator = tfs + k1 * (1 - b + b * lengths / avgdl)

        scores[rows[found]] += idf * numerator / denominator

    # Get the top matching documents
    candidates = np.flatnonzero(scores > 0)
    ranked = candidates[np.lexsort((docs.ids[candidates], -scores[candidates]))][:top_n]
    return docs.results(docs.ids[ranked])


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is 
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the 
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use 
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the 
        staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. 

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each 
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)

    # BEGIN SOLUTION
    body_index, _, _, docs = load_data()
    res = rank_body(query, body_index, docs)
    # END SOLUTION

    return jsonify(res)

@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF 
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO 
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the 
        tokenization and remove stopwords. For example, a document 
        with a title that matches two distinct query words will be ranked before a 
        document with a title that matches only one distinct query word, 
        regardless of the number of times the term appeared in the title (or 
        query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)

    # BEGIN SOLUTION
    _, title_index, _, docs = load_data()
    res = rank_binary(query, title_index, docs, TITLE_DIR)
    # END SOLUTION

    return jsonify(res)

@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD 
        IN THE ANCHOR TEXT of articles, ordered in descending order of the 
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page. 
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment 
        3 (GCP part) to do the tokenization and remove stopwords. For example, 
        a document with a anchor text that matches two distinct query words will 
        be ranked before a document with anchor text that matches only one 
        distinct query word, regardless of the number of times the term appeared 
        in the anchor text (or query). 

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to 
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)

    # BEGIN SOLUTION
    _, _, anchor_index, docs = load_data()
    res = rank_binary(query, anchor_index, docs, ANCHOR_DIR)
    # END SOLUTION

    return jsonify(res)

@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs. 

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the 
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION

    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=True)
