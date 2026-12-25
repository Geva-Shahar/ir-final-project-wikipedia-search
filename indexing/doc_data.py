"""Title, length and norm of every Wikipedia page.

Files (all sorted by page id):
- doc_ids.npy: page ids
- doc_len.npy: number of words without stopwords (for BM25)
- doc_norm.npy: tf-idf vector length (for cosine similarity)
- titles.bin: all titles joined together
- title_offsets.npy: where each title starts in titles.bin

Example:
docs = DocData.load('doc_data')
docs.results([12, 25])  # [('12', 'Anarchism'), ('25', 'Autism')]
"""
import os
import numpy as np


class DocData:
    """Fast access to page data by page id."""
    FILES = ('doc_ids.npy', 'doc_len.npy', 'doc_norm.npy', 'title_offsets.npy', 'titles.bin')

    def __init__(self, ids, lengths, norms, offsets, titles):
        """Use load() or build() instead of calling this directly."""
        self.ids, self._len, self._norm = ids, lengths, norms
        self._offsets, self._titles = offsets, titles

    @classmethod
    def build(cls, ids, titles, lengths, norms):
        """Create the arrays from four lists in the same order."""
        # Sort by page id, so that find() can use binary search.
        order = np.argsort(np.asarray(ids, dtype=np.int64), kind='stable')
        ids = np.asarray(ids, dtype=np.uint32)[order]
        encoded = [titles[i].encode('utf8') for i in order]
        # Title i is between offsets[i] and offsets[i + 1].
        offsets = np.zeros(len(ids) + 1, dtype=np.int64)
        np.cumsum([len(t) for t in encoded], out=offsets[1:])
        return cls(ids, np.asarray(lengths, dtype=np.uint32)[order],
                   np.asarray(norms, dtype=np.float32)[order], offsets, b''.join(encoded))

    def save(self, folder):
        """Save all the files in a local folder."""
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, 'doc_ids.npy'), self.ids)
        np.save(os.path.join(folder, 'doc_len.npy'), self._len)
        np.save(os.path.join(folder, 'doc_norm.npy'), self._norm)
        np.save(os.path.join(folder, 'title_offsets.npy'), self._offsets)
        with open(os.path.join(folder, 'titles.bin'), 'wb') as f:
            f.write(self._titles)

    @classmethod
    def load(cls, folder):
        """Load all the files from a local folder."""
        arrays = [np.load(os.path.join(folder, name)) for name in cls.FILES[:4]]
        with open(os.path.join(folder, 'titles.bin'), 'rb') as f:
            return cls(*arrays, f.read())

    def __len__(self):
        """Number of pages."""
        return len(self.ids)

    def find(self, wiki_ids):
        """Return the row of each page id, and True/False for whether it exists."""
        wiki_ids = np.asarray(wiki_ids, dtype=np.int64)
        # Use the same number type as self.ids, which is faster.
        rows = np.searchsorted(self.ids, np.clip(wiki_ids, 0, 2**32 - 1).astype(np.uint32))
        rows = np.minimum(rows, len(self.ids) - 1)
        return rows, self.ids[rows] == wiki_ids

    def lengths(self, wiki_ids):
        """Page lengths (0 for unknown ids)."""
        rows, found = self.find(wiki_ids)
        return np.where(found, self._len[rows], 0)

    def norms(self, wiki_ids):
        """Page norms (0 for unknown ids)."""
        rows, found = self.find(wiki_ids)
        return np.where(found, self._norm[rows], 0.0)

    def title(self, row):
        """Title of one row."""
        return self._titles[self._offsets[row]:self._offsets[row + 1]].decode('utf8')

    def results(self, wiki_ids):
        """Return [(id, title), ...] for the search functions. Skips unknown ids."""
        rows, found = self.find(wiki_ids)
        # Ids are returned as text, like in queries_train.json.
        return [(str(i), self.title(r))
                for i, r, ok in zip(self.ids[rows].tolist(), rows.tolist(), found.tolist()) if ok]
