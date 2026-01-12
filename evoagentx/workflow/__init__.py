__all__ = [
    "WorkFlowGenerator",
    "WorkFlowGraph",
    "WorkFlow",
    "ActionGraph",
    "QAActionGraph",
    "SequentialWorkFlowGraph",
    "SEWWorkFlowGraph",
]


def __getattr__(name: str):
    if name == "WorkFlowGenerator":
        from .workflow_generator import WorkFlowGenerator

        return WorkFlowGenerator
    if name in {"WorkFlowGraph", "SequentialWorkFlowGraph", "SEWWorkFlowGraph"}:
        from .workflow_graph import WorkFlowGraph, SequentialWorkFlowGraph, SEWWorkFlowGraph

        return {"WorkFlowGraph": WorkFlowGraph, "SequentialWorkFlowGraph": SequentialWorkFlowGraph, "SEWWorkFlowGraph": SEWWorkFlowGraph}[name]
    if name == "WorkFlow":
        from .workflow import WorkFlow

        return WorkFlow
    if name in {"ActionGraph", "QAActionGraph"}:
        from .action_graph import ActionGraph, QAActionGraph

        return {"ActionGraph": ActionGraph, "QAActionGraph": QAActionGraph}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
