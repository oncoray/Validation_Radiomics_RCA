"""Normalisation methods used when reconstructing published signatures."""



def z_score_norm(feature):
    """Standardise using the input standard deviation; return zero for constant features."""
    if feature.std() == 0:
        return 0
    else:
        return (feature - feature.mean())/feature.std() 

def min_max_norm(feature):
    """Scale by the input range; return zero for constant features."""
    if (feature.max() - feature.min()) == 0:
        return 0
    else:
        return (feature - feature.min())/(feature.max() - feature.min())
normalize_strat = {
    'z_score': z_score_norm,
    'min_max':min_max_norm}
