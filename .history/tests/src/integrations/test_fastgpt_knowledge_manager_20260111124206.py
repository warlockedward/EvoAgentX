import json
import tempfile
import unittest
from pathlib import Path

from evoagentx.integrations.fastgpt.knowledge_manager import FastGPTKnowledgeConfig, FastGPTKnowledgeManager


class TestFastGPTKnowledgeManager(unittest.TestCase):
    def test_refresh_writes_outputs_and_merges_tools(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            upstream = root / ".fastgpt_upstream"
            docs = upstream / "document"
            tools_dir = root / "tool_catalogs"
            knowledge = root / ".fastgpt_knowledge"

            (docs / "content").mkdir(parents=True, exist_ok=True)
            tools_dir.mkdir(parents=True, exist_ok=True)
            upstream.mkdir(parents=True, exist_ok=True)

            (docs / "content" / "workflow.mdx").write_text(
                "# Workflow\n\nflowNodeType: chatNode\ninputs: userChatInput\noutputs: answerText\n",
                encoding="utf-8",
            )
            (tools_dir / "tools.json").write_text(
                json.dumps(
                    [
                        {"tool_name": "ZabbixGetItemValue", "description": "Get metrics from Zabbix"},
                        {"name": "community-textEditor", "description": "Compose input text"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            cfg = FastGPTKnowledgeConfig(
                upstream_dir=upstream,
                docs_dir=docs,
                knowledge_dir=knowledge,
                tool_catalog_dirs=[tools_dir],
                max_total_chars=50_000,
            )
            mgr = FastGPTKnowledgeManager(cfg)
            result = mgr.refresh(update_upstream=False)

            self.assertTrue(Path(result["knowledge_text_path"]).is_file())
            self.assertTrue(Path(result["tool_catalog_path"]).is_file())
            self.assertTrue(Path(result["manifest_path"]).is_file())

            ctx = mgr.load_prompt_context(max_chars=2000)
            self.assertIn("flowNodeType", ctx)
            self.assertIn("chatNode", ctx)

            tools = mgr.load_tool_catalog()
            names = {t.get("tool_name") or t.get("name") for t in tools}
            self.assertIn("ZabbixGetItemValue", names)
            self.assertIn("community-textEditor", names)

