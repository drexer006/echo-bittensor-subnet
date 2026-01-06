import random
import bittensor as bt
import numpy as np
from typing import List


def check_uid_availability(
    metagraph: "bt.metagraph.Metagraph", uid: int, vpermit_tao_limit: int
) -> bool:
    """Check if uid is available. The UID should be available if it is serving and has less than vpermit_tao_limit stake
    Args:
        metagraph (:obj: bt.metagraph.Metagraph): Metagraph object
        uid (int): uid to be checked
        vpermit_tao_limit (int): Validator permit tao limit
    Returns:
        bool: True if uid is available, False otherwise
    """
    # Filter non serving axons.
    if not metagraph.axons[uid].is_serving:
        return False
    # Filter validator permit > 1024 stake.
    if metagraph.validator_permit[uid]:
        if metagraph.S[uid] > vpermit_tao_limit:
            return False
    # Available otherwise.
    return True

def get_all_miner_uids(self) -> List[int]:
    """Returns all miner uids from the metagraph.
    Args:
        self (bittensor.neuron.Neuron): The neuron object which contains all the necessary state for the validator.
    Returns:
        uids (List[int]): All miner uids.
    """
    uids = []
    for uid in range(self.metagraph.n.item()):
        if uid == self.uid:
            continue
        uid_is_available = check_uid_availability(
            self.metagraph, uid, self.config.neuron.vpermit_tao_limit
        )
        if uid_is_available:
            uids.append(uid)
    return uids

def get_random_uids(self, k: int, among_uids: List[int] = None) -> np.ndarray:
    """Returns k available random uids from the list of uids.
    Args:
        k (int): Number of uids to return.
        among_uids (List[int]): List of uids to sample from.
    Returns:
        uids (np.ndarray): Randomly sampled available uids.
    Notes:
        If `k` is larger than the number of available `uids`, set `k` to the number of available `uids`.
    """
    if among_uids is None:
        return None

    num_available = len(among_uids)
    if num_available == 0:
        return None

    if k >= num_available:
        return np.array(among_uids, dtype=int)

    selected_uids = np.random.choice(among_uids, size=k, replace=False)
    return selected_uids
