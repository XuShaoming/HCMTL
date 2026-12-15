import numpy as np
from sklearn.metrics import r2_score

def per_sample_RMSE(y_true, y_pred, unknown):
    error = np.square(y_true-y_pred)													# PER CHANNEL ERROR
    mask = (y_true!=unknown).astype(np.float32)											# CREATE MASK
    error = error * mask																# MULTIPLY MASK
    error, mask = np.sum(error, axis=2), (np.sum(mask, axis=2)>0).astype(np.float32)	# PER INSTANCE ERROR
    error = np.sum(error)/np.sum(mask)													# MEAN OF INSTANCE ERROR
    error = np.sqrt(error)																# ROOT OF MEAN ERROR
    return error

def per_sample_R2(y_true, y_pred, unknown):
    mask = (y_true!=unknown)
    score = r2_score(y_true[mask], y_pred[mask])
    return score

def per_node_RMSE(y_true, y_pred, unknown):
    error = np.square(y_true-y_pred)                                                    # PER SAMPLE ERROR
    mask = (y_true!=unknown).astype(np.float32)											# CREATE MASK
    error = error * mask																# MULTIPLY MASK
    error, mask = np.sum(error, axis=2), (np.sum(mask, axis=2)>0).astype(np.float32)	# PER INSTANCE ERROR
    error = np.sum(error, axis=1)/np.sum(mask, axis=1)									# PER LAKE ERROR
    error = np.sqrt(error)																# ROOT OF LAKE ERROR
    return error

def per_node_R2(y_true, y_pred, unknown):
    score = []
    for node in range(y_true.shape[0]):
        mask = (y_true[node]!=unknown)
        score.append(r2_score(y_true[node][mask], y_pred[node][mask]))
    score = np.array(score)
    return score

def per_node_RMSE_segment(y_true, y_pred, unknown):
    error = np.square(y_true-y_pred)                                                    # PER SAMPLE ERROR
    mask = (y_true!=unknown).astype(np.float32)											# CREATE MASK
    error = error * mask																# MULTIPLY MASK
    error, mask = np.sum(error, axis=-1), (np.sum(mask, axis=-1)>0).astype(np.float32)	# PER INSTANCE ERROR
    
    error = np.sum(error, axis=(1,2))/np.sum(mask, axis=(1,2))							# PER LAKE ERROR
    error = np.sqrt(error)																# ROOT OF LAKE ERROR
    return error

def per_node_R2_segment(y_true, y_pred, unknown):
    score = []
    for node in range(y_true.shape[0]):
        mask = (y_true[node]!=unknown)
        score.append(r2_score(y_true[node][mask], y_pred[node][mask]))
    score = np.array(score)
    return score

def _get_fdc(da: np.ndarray) -> np.ndarray:
    # sort in decending order 
    return np.sort(da)[::-1]

def fdc_fms(obs: np.ndarray, sim: np.ndarray, lower: float = 0.2, upper: float = 0.7) -> float:
    r"""Calculate the slope of the middle section of the flow duration curve [#]_
    
    .. math:: 
        \%\text{BiasFMS} = \frac{\left | \log(Q_{s,\text{lower}}) - \log(Q_{s,\text{upper}}) \right | - 
            \left | \log(Q_{o,\text{lower}}) - \log(Q_{o,\text{upper}}) \right |}{\left | 
            \log(Q_{s,\text{lower}}) - \log(Q_{s,\text{upper}}) \right |} \times 100,
            
    where :math:`Q_{s,\text{lower/upper}}` corresponds to the FDC of the simulations (here, `sim`) at the `lower` and
    `upper` bound of the middle section and :math:`Q_{o,\text{lower/upper}}` similarly for the observations (here, 
    `obs`).
    
    Parameters
    ----------
    obs : ndarray
        Observed time series.
    sim : ndarray
        Simulated time series.
    lower : float, optional
        Lower bound of the middle section in range ]0,1[, by default 0.2
    upper : float, optional
        Upper bound of the middle section in range ]0,1[, by default 0.7
        
    Returns
    -------
    float
        Slope of the middle section of the flow duration curve.
    
    References
    ----------
    .. [#] Yilmaz, K. K., Gupta, H. V., and Wagener, T. ( 2008), A process-based diagnostic approach to model 
        evaluation: Application to the NWS distributed hydrologic model, Water Resour. Res., 44, W09417, 
        doi:10.1029/2007WR006716. 
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 1:
        return np.nan

    if any([(x <= 0) or (x >= 1) for x in [upper, lower]]):
        raise ValueError("upper and lower have to be in range ]0,1[")

    if lower >= upper:
        raise ValueError("The lower threshold has to be smaller than the upper.")

    # get arrays of sorted (descending) discharges
    obs = _get_fdc(obs)
    sim = _get_fdc(sim)

    # for numerical reasons change 0s to 1e-6. Simulations can still contain negatives, so also reset those.
    sim[sim <= 0] = 1e-6
    obs[obs == 0] = 1e-6

    # calculate fms part by part
    qsm_lower = np.log(sim[np.round(lower * len(sim)).astype(int)])
    qsm_upper = np.log(sim[np.round(upper * len(sim)).astype(int)])
    qom_lower = np.log(obs[np.round(lower * len(obs)).astype(int)])
    qom_upper = np.log(obs[np.round(upper * len(obs)).astype(int)])

    fms = ((qsm_lower - qsm_upper) - (qom_lower - qom_upper)) / (qom_lower - qom_upper + 1e-6)

    return fms * 100


def fdc_fhv(obs: np.ndarray, sim: np.ndarray, h: float = 0.02) -> float:
    r"""Calculate the peak flow bias of the flow duration curve [#]_
    
    .. math:: \%\text{BiasFHV} = \frac{\sum_{h=1}^{H}(Q_{s,h} - Q_{o,h})}{\sum_{h=1}^{H}Q_{o,h}} \times 100,
    
    where :math:`Q_s` are the simulations (here, `sim`), :math:`Q_o` the observations (here, `obs`) and `H` is the upper
    fraction of flows of the FDC (here, `h`). 
    
    Parameters
    ----------
    obs : ndarray
        Observed time series.
    sim : ndarray
        Simulated time series.
    h : float, optional
        Fraction of upper flows to consider as peak flows of range ]0,1[, be default 0.02.
        
    Returns
    -------
    float
        Peak flow bias.
    
    References
    ----------
    .. [#] Yilmaz, K. K., Gupta, H. V., and Wagener, T. ( 2008), A process-based diagnostic approach to model 
        evaluation: Application to the NWS distributed hydrologic model, Water Resour. Res., 44, W09417, 
        doi:10.1029/2007WR006716. 
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 1:
        return np.nan

    if (h <= 0) or (h >= 1):
        raise ValueError("h has to be in range ]0,1[. Consider small values, e.g. 0.02 for 2% peak flows")

    # get arrays of sorted (descending) discharges
    obs = _get_fdc(obs)
    sim = _get_fdc(sim)

    # subset data to only top h flow values
    obs = obs[:np.round(h * len(obs)).astype(int)]
    sim = sim[:np.round(h * len(sim)).astype(int)]

    fhv = np.sum(sim - obs) / np.sum(obs)

    return fhv * 100


def fdc_flv(obs: np.ndarray, sim: np.ndarray, l: float = 0.3) -> float:
    r"""Calculate the low flow bias of the flow duration curve [#]_
    
    .. math:: 
        \%\text{BiasFMS} = -1 \frac{\sum_{l=1}^{L}[\log(Q_{s,l}) - \log(Q_{s,L})] - \sum_{l=1}^{L}[\log(Q_{o,l})
            - \log(Q_{o,L})]}{\sum_{l=1}^{L}[\log(Q_{o,l}) - \log(Q_{o,L})]} \times 100,
    
    where :math:`Q_s` are the simulations (here, `sim`), :math:`Q_o` the observations (here, `obs`) and `L` is the lower
    fraction of flows of the FDC (here, `l`). 
    
    Parameters
    ----------
    obs : ndarray
        Observed time series.
    sim : ndarray
        Simulated time series.
    l : float, optional
        Fraction of lower flows to consider as low flows of range ]0,1[, be default 0.3.
        
    Returns
    -------
    float
        Low flow bias.
    
    References
    ----------
    .. [#] Yilmaz, K. K., Gupta, H. V., and Wagener, T. ( 2008), A process-based diagnostic approach to model 
        evaluation: Application to the NWS distributed hydrologic model, Water Resour. Res., 44, W09417, 
        doi:10.1029/2007WR006716. 
    """
    # verify inputs
    _validate_inputs(obs, sim)

    # get time series with only valid observations
    obs, sim = _mask_valid(obs, sim)

    if len(obs) < 1:
        return np.nan

    if (l <= 0) or (l >= 1):
        raise ValueError("l has to be in range ]0,1[. Consider small values, e.g. 0.3 for 30% low flows")

    # get arrays of sorted (descending) discharges
    obs = _get_fdc(obs)
    sim = _get_fdc(sim)

    # for numerical reasons change 0s to 1e-6. Simulations can still contain negatives, so also reset those.
    sim[sim <= 0] = 1e-6
    obs[obs == 0] = 1e-6

    obs = obs[-np.round(l * len(obs)).astype(int):]
    sim = sim[-np.round(l * len(sim)).astype(int):]

    # transform values to log scale
    obs = np.log(obs)
    sim = np.log(sim)

    # calculate flv part by part
    qsl = np.sum(sim - sim.min())
    qol = np.sum(obs - obs.min())

    flv = -1 * (qsl - qol) / (qol + 1e-6)

    return flv * 100

def per_node_metric(y_true, y_pred, unknown, func):
    score = []
    for node in range(y_true.shape[0]):
        mask = (y_true[node]!=unknown)
        score.append(func(y_true[node][mask], y_pred[node][mask]))
    score = np.array(score)
    return score