import json
import tempfile
import unittest
from pathlib import Path

from evoagentx.integrations.fastgpt.node_catalog import FastGPTNodeCatalog, FastGPTNodeCatalogConfig


class TestFastGPTNodeCatalog(unittest.TestCase):
    def test_load_and_get_template(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta = root / "meta.json"
            meta.write_text(json.dumps({"pages": ["ai_chat", "loop"]}, ensure_ascii=False), encoding="utf-8")
            catalog_path = root / "node_catalog.json"
            catalog_path.write_text(
                json.dumps(
                    {
                        "source": "test",
                        "templates": {
                            "chatNode": {"flowNodeType": "chatNode", "inputs": [{"key": "systemPrompt", "value": ""}]},
                            "loop": {"flowNodeType": "loop", "inputs": []},
                        },
                        "counts": {"chatNode": 1, "loop": 1},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            cfg = FastGPTNodeCatalogConfig(upstream_meta_path=meta, catalog_path=catalog_path)
            cat = FastGPTNodeCatalog(cfg).load()
            self.assertEqual(cat.documented_pages(), ["ai_chat", "loop"])
            t = cat.get_template("chatNode")
            self.assertIsInstance(t, dict)
            self.assertEqual(t["flowNodeType"], "chatNode")

