import unittest
from unittest.mock import patch

import faiss
import numpy as np
import pandas as pd

from rag_ferrocarriles import RailwaySearch, context_for, generate, DF_PATH


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.search = RailwaySearch(pd.DataFrame({
            "Origen": ["Río", "Río Norte", "Río Norte", "Costa"],
            "Destino": ["Mar", "Mar", "Mar", "Sur"],
        }))

    def test_longest_name_and_duplicate_routes(self):
        hits = self.search.search("¿Entre RIO-NORTE y Mar?")
        self.assertEqual([h["row"] for h in hits], [1, 2])

    def test_reverse(self):
        self.assertEqual(self.search.search("Mar a Río")[0]["method"], "reverse")

    def test_missing(self):
        for question in ("entre Río y Sur", "desde Río hasta X", "", "Río Mar Costa"):
            self.assertEqual(self.search.search(question), [])

    def test_limit(self):
        with self.assertRaises(ValueError):
            self.search.search("Mar", 0)

    def test_hybrid_filter(self):
        index = faiss.IndexFlatL2(2)
        index.add(np.array([[0, 1], [1, 0], [0, -1], [0.99, 0.01]], dtype="float32"))
        class Encoder:
            def encode(self, questions, **kwargs):
                return np.array([[1, 0]], dtype="float32")
        self.search.semantic = Encoder(), index, np.array([0, 3, 2, 1])
        self.assertEqual(self.search.search("Mar", 1)[0]["row"], 1)
        self.assertEqual(self.search.search("tramos", 1)[0]["row"], 3)

    def test_railway_regression(self):
        search = RailwaySearch(pd.read_csv(DF_PATH))
        hits = search.search("¿Cuál es la longitud del tramo entre Olloniego y Ablana?")
        self.assertEqual(hits[0]["attrs"]["Destino"], "ABLAÑA")
        self.assertIn("Longitud=3743", context_for(hits))


class GenerationTests(unittest.TestCase):
    @patch("rag_ferrocarriles.requests.post")
    def test_stream(self, post):
        response = post.return_value.__enter__.return_value
        response.iter_lines.return_value = [b'{"message":{"content":"ok"}}', b'{"done":true}']
        self.assertEqual(list(generate("fila=1", "Q", "test", True)), ["ok", ""])
        self.assertIn("fila=1", post.call_args.kwargs["json"]["messages"][1]["content"])

    @patch("rag_ferrocarriles.requests.post")
    def test_incomplete_stream(self, post):
        post.return_value.__enter__.return_value.iter_lines.return_value = []
        with self.assertRaises(RuntimeError):
            list(generate("context", "Q", "test", True))

    @patch("rag_ferrocarriles.requests.post")
    def test_no_stream(self, post):
        post.return_value.__enter__.return_value.json.return_value = {"message": {"content": "ok"}}
        self.assertEqual(list(generate("ctx", "Q", "test", False)), ["ok"])
