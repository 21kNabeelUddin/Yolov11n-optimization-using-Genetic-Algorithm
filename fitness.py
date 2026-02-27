import ga_config as config

def compute_fitness(map50, flops):
    """
    Fitness = (mAP / mAP_baseline) - lambda * (FLOPs / FLOPs_baseline)
    """
    acc_score = map50 / config.BASELINE_MAP50
    flops_score = flops / config.BASELINE_FLOPS
    
    fitness = acc_score - config.LAMBDA_FLOPS * flops_score
    
    # Optional: Hard constraint for accuracy dropdown
    # if acc_score < 0.8: fitness -= 1.0 # Penalty
    
    return fitness, acc_score, flops_score
