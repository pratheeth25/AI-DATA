import unittest
from unittest.mock import patch, MagicMock
from config import SMALL,LARGE
from gateway.llm_gateway import request
from gateway.router import route


class Routing(unittest.TestCase):
    def test_choice(self):
        names = [SMALL,LARGE]
        self.assertEqual(route("Explain duplicates",names)[0],SMALL)
        self.assertEqual(route("Plan repairs",names)[0],LARGE)
        self.assertEqual(route("Plan repairs",names,"Small Model")[0],SMALL)
        self.assertEqual(route("Explain",["qwen2.5:0.5b"])[0],"qwen2.5:0.5b")

    @patch("gateway.llm_gateway.urlopen")
    def test_retry(self,open_url):
        response = MagicMock()
        response.read.side_effect = [b'{"response":"invalid"}', b'{"response":"{}"}']
        open_url.return_value.__enter__.return_value = response
        history = []
        self.assertIsNone(request("Explain",history,[SMALL,LARGE]))
        self.assertEqual([r["model"] for r in history],[SMALL,LARGE])
        self.assertFalse(any(r["success"] for r in history))
