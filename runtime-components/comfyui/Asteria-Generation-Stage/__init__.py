from .music_graph_safety import install_runtime
from .model_paths import install as install_model_paths
import folder_paths

install_runtime()
install_model_paths(folder_paths)

from .nodes import NODE_CLASS_MAPPINGS
from .hybrid import HybridModel
from .sampling import NODE_CLASS_MAPPINGS as SAMPLING_NODES
from .branch_nodes import NODE_CLASS_MAPPINGS as BRANCH_NODES
from .word_nodes import NODE_CLASS_MAPPINGS as WORD_NODES
from .comparison import NODE_CLASS_MAPPINGS as COMPARISON_NODES
from .execution import NODE_CLASS_MAPPINGS as EXECUTION_NODES
from .apg import NODE_CLASS_MAPPINGS as APG_NODES
from .ssg import NODE_CLASS_MAPPINGS as SSG_NODES
from .hiwave import NODE_CLASS_MAPPINGS as HIWAVE_NODES
from .rega import NODE_CLASS_MAPPINGS as REGA_NODES
from .anima_sag import NODE_CLASS_MAPPINGS as ANIMA_SAG_NODES

NODE_CLASS_MAPPINGS["AsteriaHybridModel"] = HybridModel
NODE_CLASS_MAPPINGS.update(SAMPLING_NODES)
NODE_CLASS_MAPPINGS.update(BRANCH_NODES)
NODE_CLASS_MAPPINGS.update(WORD_NODES)
NODE_CLASS_MAPPINGS.update(COMPARISON_NODES)
NODE_CLASS_MAPPINGS.update(EXECUTION_NODES)
NODE_CLASS_MAPPINGS.update(APG_NODES)
NODE_CLASS_MAPPINGS.update(SSG_NODES)
NODE_CLASS_MAPPINGS.update(HIWAVE_NODES)
NODE_CLASS_MAPPINGS.update(REGA_NODES)
NODE_CLASS_MAPPINGS.update(ANIMA_SAG_NODES)

__all__ = ["NODE_CLASS_MAPPINGS"]
