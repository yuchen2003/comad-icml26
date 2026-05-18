REGISTRY = {}

from .transfer.tr_agent import UnifiedTrActor, SingleTaskActor, TrActor
REGISTRY["tr_mh_rnn"] = UnifiedTrActor
REGISTRY["tr_sh_rnn"] = SingleTaskActor
REGISTRY["tr_rnn"] = TrActor
