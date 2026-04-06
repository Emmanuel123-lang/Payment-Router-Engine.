def choose_settlement_route(success_probs, pred_latency, pred_cost, congestion_scores=None):
    """
    Choose the best processor for settlement with graceful degradation.

    Parameters:
        success_probs (dict): predicted success probability for each processor
        pred_latency (dict): predicted latency for each processor
        pred_cost (dict): predicted cost for each processor
        congestion_scores (dict, optional): predicted congestion for each processor

    Returns:
        str: chosen processor
    """
    # Defaults for missing congestion scores
    if congestion_scores is None:
        congestion_scores = {p: 0.0 for p in success_probs.keys()}

    # Thresholds for settlement-conscious routing
    SUCCESS_THRESHOLD = 0.80
    MAX_LATENCY = 250
    MAX_CONGESTION = 0.85

    decisions = {}
