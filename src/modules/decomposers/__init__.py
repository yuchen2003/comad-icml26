REGISTRY = {}

from .sc2_decomposer import SC2Decomposer
REGISTRY["sc2_decomposer"] = SC2Decomposer

from .sc2_v2_decomposer import SC2V2Decomposer
REGISTRY["sc2_v2_decomposer"] = SC2V2Decomposer

from .cn_decomposer import MPEDecomposer
REGISTRY["mpe_decomposer"] = MPEDecomposer

from .lbf_decomposer import GymDecomposer
REGISTRY["gymma_decomposer"] = GymDecomposer

from .mamujoco_decomposer import MamujocoDecomposer
REGISTRY["mamujoco_decomposer"] = MamujocoDecomposer
