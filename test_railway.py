"""Offline regression tests for railway retrieval and Ollama response handling."""

import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd

from rag_ferrocarriles import RailwaySearch, context_for, generate, DF_PATH


class RetrievalTests(unittest.TestCase):
    """Exercise endpoint matching, vector filtering and a known railway regression."""
    def setUp(self):
        """Include overlapping names and two distinct rows for the same route."""
        self.search = RailwaySearch(pd.DataFrame({
            "Origen": ["Río", "Río Norte", "Río Norte", "Costa"],
            "Destino": ["Mar", "Mar", "Mar", "Sur"],
        }))

    def test_longest_name_and_duplicate_routes(self):
        """Preserve both records after folding accents and splitting punctuation."""
        hits = self.search.search("¿Entre RIO-NORTE y Mar?")
        self.assertEqual([h["row"] for h in hits], [1, 2])

    def test_reverse(self):
        """Label reversed evidence so callers can see the stored direction."""
        self.assertEqual(self.search.search("Mar a Río")[0]["method"], "reverse")

    def test_missing(self):
        """Abstain for disconnected, incomplete, empty or multi-stop requests."""
        for question in ("entre Río y Sur", "desde Río hasta X", "", "Río Mar Costa"):
            self.assertEqual(self.search.search(question), [])

    def test_limit(self):
        """Reject invalid limits before attempting any model initialization."""
        with self.assertRaises(ValueError):
            self.search.search("Mar", 0)

    def test_hybrid_filter(self):
        """Check that filtering uses CSV positions after mapping FAISS neighbors."""
        index = faiss.IndexFlatL2(2)
        index.add(np.array([[0, 1], [1, 0], [0, -1], [0.99, 0.01]], dtype="float32"))
        class Encoder:
            """Return a fixed query vector so the ranking is deterministic."""
            def encode(self, questions, **kwargs):
                """Point the query exactly at vector 1, which maps to row 3."""
                return np.array([[1, 0]], dtype="float32")
        # The nearest vector belongs to Costa–Sur. Restricting to Mar must
        # skip that row and select the next nearest vector, mapped to row 1.
        self.search.semantic = Encoder(), index, np.array([0, 3, 2, 1])
        self.assertEqual(self.search.search("Mar", 1)[0]["row"], 1)
        self.assertEqual(self.search.search("tramos", 1)[0]["row"], 3)

    def test_railway_regression(self):
        """Check the real segment previously missed by the vector-only search."""
        search = RailwaySearch(pd.read_csv(DF_PATH))
        hits = search.search("¿Cuál es la longitud del tramo entre Olloniego y Ablana?")
        self.assertEqual(hits[0]["attrs"]["Destino"], "ABLAÑA")
        self.assertIn("Longitud=3743", context_for(hits))


class GenerationTests(unittest.TestCase):
    """Exercise the HTTP response contract without running a language model."""
    @patch("rag_ferrocarriles.requests.post")
    def test_stream(self, post):
        """Verify context transmission and a terminal event without content."""
        response = post.return_value.__enter__.return_value
        response.iter_lines.return_value = [b'{"message":{"content":"ok"}}', b'{"done":true}']
        self.assertEqual(list(generate("fila=1", "Q", "test", True)), ["ok", ""])
        self.assertIn("fila=1", post.call_args.kwargs["json"]["messages"][1]["content"])

    @patch("rag_ferrocarriles.requests.post")
    def test_incomplete_stream(self, post):
        """An exhausted connection without a done event must report a failure."""
        post.return_value.__enter__.return_value.iter_lines.return_value = []
        with self.assertRaises(RuntimeError):
            list(generate("context", "Q", "test", True))

    @patch("rag_ferrocarriles.requests.post")
    def test_no_stream(self, post):
        """Decode the single message returned when streaming is disabled."""
        post.return_value.__enter__.return_value.json.return_value = {"message": {"content": "ok"}}
        self.assertEqual(list(generate("ctx", "Q", "test", False)), ["ok"])
